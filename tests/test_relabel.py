import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim import AdamW

import cli.relabel_boards as relabel_boards
from architecture.models import ChessNet
from chess_engine import ValueNetEvaluator, choose_move, decode_tokens, score_moves
from cli.relabel_boards import main
from common.checkpoint import save_checkpoint
from common.config.schemas import RunConfig, TrainingConfig
from data.board import encode_fen, write_board_meta, write_board_split
from _chess_helpers import FIFTY_MOVES, board_rows, chess_cfg, chess_fens, chess_model  # pyright: ignore[reportMissingImports]


def _dataset(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> tuple[Path, Path, ChessNet]:
    fens = chess_fens(2, 40)
    rows, results = board_rows(fens), np.random.default_rng(0).choice([0.0, 0.5, 1.0], size=len(fens)).astype(np.float32)
    data, model = tmp_path / "games", chess_model()
    write_board_split(data, "train", [(rows, results)])
    write_board_split(data, "val", [(rows[:5], results[:5])])
    write_board_meta(data, source="unit", train_positions=len(rows), val_positions=5, value="game result")
    run_cfg = RunConfig(run_name="c", seed=1, data_dir=data, checkpoint_dir=tmp_path, training=tiny_train_cfg,
                        model=chess_cfg())
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=AdamW(model.parameters()), global_step=0, epoch=0, run_cfg=run_cfg)
    return data, tmp_path / "c.pt", model


def _args(data: Path, checkpoint: Path, out: Path, *extra: str) -> list[str]:
    return ["--data-dir", str(data), "--checkpoint", str(checkpoint), "--out-dir", str(out), "--device", "cpu", "--num-workers", "0",
            "--positions", "40", "--part-positions", "15", "--batch-positions", "7", *extra]


def _read(out: Path, split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    return np.fromfile(out / f"{split}_boards.bin", dtype=np.uint8).reshape(-1, 67), np.fromfile(out / f"{split}_outcomes.bin", dtype=np.float32).reshape(-1, 3)


def _best(row: np.ndarray, evaluator: ValueNetEvaluator) -> tuple[float, np.ndarray, list[int] | None]:
    """(value, outcomes, position after the move or None) of the engine's depth-1 move"""
    board = decode_tokens(row.tolist())
    value = max(value for _, value in score_moves(board, evaluator))
    board.push(choose_move(board, evaluator))
    if board.is_checkmate():
        return value, np.array([0, 0, 1]), None
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
        return value, np.array([0, 1, 0]), None
    after = encode_fen(board.fen(en_passant="legal"))
    return value, evaluator.predict(torch.tensor([after]))[1][0].numpy()[::-1], after


def test_relabel_writes_human_positions_then_own_moves(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    data, checkpoint, model = _dataset(tmp_path, tiny_train_cfg)
    out, evaluator = tmp_path / "out", ValueNetEvaluator(model)
    main(_args(data, checkpoint, out, "--mix", "0.25", "--first-position", "1"))

    source = np.fromfile(data / "train_boards.bin", dtype=np.uint8).reshape(-1, 67)
    results = np.fromfile(data / "train_values.bin", dtype=np.float32)
    assert len(source) == 85
    rows = 1 + 2 * np.arange(40)
    human = [_best(row, evaluator) for row in source[rows]]
    own = [after for *_, after in human if after is not None]
    own_look = [_best(np.array(after), evaluator) for after in own]
    assert 0 < len(own) < 40

    boards, outcomes = _read(out)
    assert np.array_equal(boards[:40], source[rows]) and boards[40:].tolist() == own
    one_hot = np.stack([results[rows] == 0, results[rows] == 0.5, results[rows] == 1], axis=1)
    assert np.allclose(outcomes[:40], 0.25 * one_hot + 0.75 * np.array([o for _, o, _ in human]), atol=1e-6)
    assert np.allclose(outcomes[40:], np.array([o for _, o, _ in own_look]), atol=1e-6)

    val_boards, val_outcomes = _read(out, "val")
    assert np.array_equal(val_boards, source[:5]) and (val_outcomes @ np.array([0, 0.5, 1])).tolist() == results[:5].tolist()

    meta = json.loads((out / "meta.json").read_text())
    assert json.loads(capsys.readouterr().out) == meta and not (out / "parts").exists()
    assert meta["labels"] == "outcomes" and (meta["train_positions"], meta["val_positions"]) == (40 + len(own), 5)
    assert (meta["human_positions"], meta["own_positions"], meta["skipped"]) == (40, len(own), 40 - len(own))
    assert (meta["first_position"], meta["step"], meta["mix"]) == (1, 2, 0.25)
    assert meta["mean_result"] == pytest.approx(float(results[rows].mean()))
    assert meta["mean_lookahead_human"] == pytest.approx(np.mean([v for v, *_ in human]), abs=1e-6)
    assert meta["mean_lookahead_own"] == pytest.approx(np.mean([v for v, *_ in own_look]), abs=1e-6)


def test_positions_whose_every_move_ends_the_game_have_no_own_move(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    _, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    data, rows = tmp_path / "drawn", board_rows([FIFTY_MOVES] * 3)
    for split in ("train", "val"):
        write_board_split(data, split, [(rows, np.array([1.0, 0.0, 0.5]))])
    write_board_meta(data, source="unit", train_positions=3, val_positions=3)
    main(_args(data, checkpoint, tmp_path / "out", "--positions", "3"))
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert (meta["train_positions"], meta["own_positions"], meta["skipped"], meta["mean_lookahead_own"]) == (3, 0, 3, None)
    assert _read(tmp_path / "out")[1].tolist() == [[0, 0.5, 0.5], [0.5, 0.5, 0], [0, 1, 0]]


def test_processes_workers_and_batches_do_not_change_the_labels(tmp_path: Path, tiny_train_cfg: TrainingConfig, capfd: pytest.CaptureFixture[str]) -> None:
    data, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    main(_args(data, checkpoint, tmp_path / "one"))
    main(_args(data, checkpoint, tmp_path / "two", "--world-size", "2", "--num-workers", "1", "--batch-positions", "4", "--part-positions", "6"))
    assert "part 4/4 of process 0" in capfd.readouterr().err  # 7 parts over 2 processes: each part is labeled once
    (boards, outcomes), (boards_2, outcomes_2) = _read(tmp_path / "one"), _read(tmp_path / "two")
    assert np.array_equal(boards, boards_2) and np.allclose(outcomes, outcomes_2, atol=1e-6)


def test_an_interrupted_relabel_resumes_from_its_parts(tmp_path: Path, tiny_train_cfg: TrainingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    data, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    main(_args(data, checkpoint, tmp_path / "whole"))
    out, save, saved = tmp_path / "out", relabel_boards.save_part, []

    def failing(path: Path, **arrays: np.ndarray) -> None:
        if len(saved) == 2:
            raise KeyboardInterrupt
        save(path, **arrays)
        saved.append(path.name)

    monkeypatch.setattr(relabel_boards, "save_part", failing)
    with pytest.raises(KeyboardInterrupt):
        main(_args(data, checkpoint, out))
    assert not (out / "meta.json").exists() and saved == ["000000.npz", "000001.npz"]

    monkeypatch.setattr(relabel_boards, "save_part", lambda path, **arrays: (saved.append(path.name), save(path, **arrays)))
    with pytest.raises(ValueError, match=r"a rerun must keep the settings of the parts in .*parts, received: \['mix'\]"):
        main(_args(data, checkpoint, out, "--mix", "0.25"))
    main(_args(data, checkpoint, out))
    assert saved[2:] == ["000002.npz"]
    assert all((out / name).read_bytes() == (tmp_path / "whole" / name).read_bytes() for name in ("train_boards.bin", "train_outcomes.bin", "meta.json"))


@pytest.mark.parametrize("extra, message", [
    (["--positions", "86"], "positions must be <= the train positions in data_dir, received: 86 > 85"),
    (["--first-position", "2"], "first_position must be < the step between positions, received: first_position=2, step=2"),
])
def test_relabel_rejects_positions_the_source_does_not_have(extra: list[str], message: str, tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    data, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    with pytest.raises(ValueError, match=message):
        main(_args(data, checkpoint, tmp_path / "out", *extra))


def test_relabel_never_overwrites_a_finished_dataset(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    data, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    main(_args(data, checkpoint, tmp_path / "out"))
    for finished in (tmp_path / "out", data):
        before = {path.name: path.read_bytes() for path in finished.iterdir()}
        with pytest.raises(ValueError, match="out_dir must not hold a finished dataset"):
            main(_args(data, checkpoint, finished))
        assert {path.name: path.read_bytes() for path in finished.iterdir()} == before


def test_relabel_rejects_a_relabeled_source(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    data, checkpoint, _ = _dataset(tmp_path, tiny_train_cfg)
    main(_args(data, checkpoint, tmp_path / "out"))
    with pytest.raises(ValueError, match="data_dir must hold game results, received: labels 'outcomes'"):
        main(_args(tmp_path / "out", checkpoint, tmp_path / "again"))


@pytest.mark.parametrize("extra, message", [
    (["--mix", "1.5"], "--mix must be in [0, 1], received: 1.5"),
    (["--positions", "0"], "--positions must be > 0, received: 0"),
    (["--first-position", "-1"], "--first-position must be >= 0, received: -1"),
    (["--num-workers", "-1"], "--num-workers must be >= 0, received: -1"),
])
def test_relabel_rejects_invalid_arguments(extra: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--data-dir", "unused", "--out-dir", "unused", "--checkpoint", "unused", *extra])
    assert message in capsys.readouterr().err
