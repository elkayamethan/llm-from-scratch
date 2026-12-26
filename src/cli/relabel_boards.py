import argparse
import json
import os
import shutil
import sys
import time
import numpy as np
import torch

from collections.abc import Iterator
from multiprocessing import Pool
from multiprocessing.pool import Pool as PoolType
from pathlib import Path
from torch.multiprocessing.spawn import spawn
from chess_engine import ValueNetEvaluator, best_moves, load_value_net, next_positions
from common.device import resolve_device
from common.parts import check_parts, file_sha256, part_path, save_part
from data.board import BOARD_TOKENS, load_board_meta, result_outcomes, write_board_meta, write_board_split


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label board positions with a value network's own one-move lookahead, and add the positions after its preferred moves.")
    parser.add_argument("--data-dir", type=Path, required=True, help="a board-value dataset of game results, from prepare-lichess")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the chess checkpoint that labels")
    parser.add_argument("--positions", type=int, default=50_000_000, help="human positions to label, spread evenly over the train split")
    parser.add_argument("--first-position", type=int, default=0, help="where the spread starts - another start gives other positions")
    parser.add_argument("--mix", type=float, default=0.5, help="weight of the game result in a human position's label")
    parser.add_argument("--world-size", type=int, default=1, help="labeling processes, one per GPU")
    parser.add_argument("--device", default=None, help="torch device, the accelerator by default")
    parser.add_argument("--batch-positions", type=int, default=128, help="positions looked ahead from together")
    parser.add_argument("--num-workers", type=int, default=None, help="move generation processes per labeling process, 0 for none")
    parser.add_argument("--part-positions", type=int, default=50_000, help="human positions per resumable part")
    args = parser.parse_args(argv)

    for flag, value in (("--positions", args.positions), ("--world-size", args.world_size), ("--batch-positions", args.batch_positions), ("--part-positions", args.part_positions)):
        if value <= 0:
            parser.error(f"{flag} must be > 0, received: {value}")
    if not 0 <= args.mix <= 1:
        parser.error(f"--mix must be in [0, 1], received: {args.mix}")
    if args.first_position < 0:
        parser.error(f"--first-position must be >= 0, received: {args.first_position}")
    if args.num_workers is None:
        args.num_workers = max(1, (os.cpu_count() or 1) // args.world_size)
    if args.num_workers < 0:
        parser.error(f"--num-workers must be >= 0, received: {args.num_workers}")

    return args


def _look_ahead(boards: np.ndarray, evaluator: ValueNetEvaluator, pool: PoolType | None, batch_positions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the lookahead values (n,) and outcomes (n, 3) of boards, and the positions after their best moves where play goes on (m, 67)"""

    batches = [boards[i : i + batch_positions] for i in range(0, len(boards), batch_positions)]
    values, outcomes, following = [np.zeros(0)], [np.zeros((0, 3), dtype=np.float32)], [np.zeros((0, BOARD_TOKENS), dtype=np.uint8)]
    for positions in map(next_positions, batches) if pool is None else pool.imap(next_positions, batches):
        undecided = torch.from_numpy(positions.boards[np.isnan(positions.decided)]).to(evaluator.device).long()
        next_values, next_outcomes = evaluator.predict(undecided)
        lookahead = best_moves(positions, next_values.cpu().numpy(), next_outcomes.cpu().numpy())
        values.append(lookahead.values)
        outcomes.append(lookahead.outcomes)
        following.append(positions.boards[lookahead.best][np.isnan(positions.decided[lookahead.best])])

    return np.concatenate(values), np.concatenate(outcomes), np.concatenate(following)


def _label(rank: int, args: argparse.Namespace, step: int, pending: list[int]) -> None:
    """
    Labels this process's share of the pending parts, every world_size-th one, and writes each to its file.

    Note: the worker pool starts before the device is touched, so forked workers never inherit a CUDA context.
    Note: only rank 0 reports progress, on stderr.
    """

    pool = Pool(args.num_workers) if args.num_workers > 0 else None
    try:
        device = resolve_device(args.device, rank=rank, world_size=args.world_size)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        evaluator = ValueNetEvaluator(load_value_net(args.checkpoint, device=device))
        all_boards = np.memmap(args.data_dir / "train_boards.bin", dtype=np.uint8, mode="r").reshape(-1, BOARD_TOKENS)
        all_results = np.memmap(args.data_dir / "train_values.bin", dtype=np.float32, mode="r")

        mine, labeled, start = pending[rank :: args.world_size], 0, time.perf_counter()
        for done, index in enumerate(mine, start=1):
            rows = args.first_position + step * np.arange(index * args.part_positions, min((index + 1) * args.part_positions, args.positions))
            boards, results = np.array(all_boards[rows]), np.array(all_results[rows])
            values, outcomes, own_boards = _look_ahead(boards, evaluator, pool, args.batch_positions)
            own_values, own_outcomes, _ = _look_ahead(own_boards, evaluator, pool, args.batch_positions)
            save_part(
                part_path(args.out_dir / "parts", index),
                human_boards=boards,
                human_outcomes=args.mix * result_outcomes(results) + (1 - args.mix) * outcomes,
                own_boards=own_boards,
                own_outcomes=own_outcomes,
                sums=np.array([results.sum(dtype=np.float64), values.sum(), own_values.sum()]),
            )
            labeled += len(boards) + len(own_boards)
            if rank == 0:
                elapsed = time.perf_counter() - start
                print(f"part {done}/{len(mine)} of process 0, {labeled / elapsed * args.world_size:,.0f} positions/s over all processes, "
                      f"about {elapsed / done * (len(mine) - done) / 3600:.1f} h left", file=sys.stderr, flush=True)
    finally:
        if pool is not None:
            pool.terminate()


def relabel(args: argparse.Namespace) -> dict:
    """
    Writes a board-value dataset with outcome labels: the human positions, then the positions after the network's preferred moves, returns meta.

    Note: a human position's label is: mix * its game result + (1 - mix) * its lookahead, an own-move position's is just the lookahead.
    Note: a rerun with the same settings labels only the missing parts, and the parts are deleted once meta.json is written.
    Note: refuses an out_dir that already holds a meta.json.
    """

    source = load_board_meta(args.data_dir)
    if source.get("labels", "values") != "values":
        raise ValueError(f"data_dir must hold game results, received: labels '{source['labels']}' in {args.data_dir}")
    if args.positions > source["train_positions"]:
        raise ValueError(f"positions must be <= the train positions in data_dir, received: {args.positions} > {source['train_positions']}")
    step = source["train_positions"] // args.positions
    if args.first_position >= step:
        raise ValueError(f"first_position must be < the step between positions, received: first_position={args.first_position}, step={step}")

    if (args.out_dir / "meta.json").exists():
        raise ValueError(f"out_dir must not hold a finished dataset, received: {args.out_dir}")

    parts = args.out_dir / "parts"
    settings = {
        "relabeled_from": str(args.data_dir),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "mix": args.mix,
        "human_positions": args.positions,
        "first_position": args.first_position,
        "step": step,
        "part_positions": args.part_positions,
    }
    check_parts(parts, settings)
    indices = range(-(-args.positions // args.part_positions))
    pending = [index for index in indices if not part_path(parts, index).exists()]
    if args.world_size == 1:
        _label(0, args, step, pending)
    else:
        spawn(_label, args=(args, step, pending), nprocs=args.world_size)

    sums, own_positions = np.zeros(3), 0

    def chunks() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        nonlocal sums, own_positions
        for kind in ("human", "own"):
            for index in indices:
                with np.load(part_path(parts, index)) as part:
                    if kind == "own":
                        sums += part["sums"]
                        own_positions += len(part["own_boards"])
                    yield part[f"{kind}_boards"], part[f"{kind}_outcomes"]

    train_positions = write_board_split(args.out_dir, "train", chunks(), labels="outcomes")
    val_boards = np.fromfile(args.data_dir / "val_boards.bin", dtype=np.uint8).reshape(-1, BOARD_TOKENS)
    val_results = np.fromfile(args.data_dir / "val_values.bin", dtype=np.float32)
    val_positions = write_board_split(args.out_dir, "val", [(val_boards, result_outcomes(val_results))], labels="outcomes")

    meta = write_board_meta(
        args.out_dir,
        source=source["source"],
        train_positions=train_positions,
        val_positions=val_positions,
        value="loss/draw/win probabilities for the side to move, val: the game result",
        labels="outcomes",
        checkpoint=str(args.checkpoint),
        **{key: value for key, value in settings.items() if key != "part_positions"},
        own_positions=own_positions,
        skipped=args.positions - own_positions,
        mean_result=float(sums[0] / args.positions),
        mean_lookahead_human=float(sums[1] / args.positions),
        mean_lookahead_own=float(sums[2] / own_positions) if own_positions else None,
    )
    shutil.rmtree(parts)

    return meta


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(relabel(_parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
