import chess
import chess.pgn
import csv
import hashlib
import io
import json
import os
import random
import re
import numpy as np
import pyarrow as pa
import argparse
import shutil
import time

from collections.abc import Iterator, Mapping, Sequence
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple
from huggingface_hub import HfApi, hf_hub_download
from pyarrow import parquet

from common.paths import DATASETS_DIR
from data.board import BOARD_TOKENS, encode_fen, write_board_split, write_board_meta


REPO = "Lichess/standard-chess-games"
REVISION = "de4e636eddf568a9394cc01fb0b9e1da04a6babf"
VALUE = "game result for the side to move: 1 win, 0.5 draw, 0 loss"
PuzzlePrefixes = Mapping[int, frozenset[tuple[str, ...]]]

_WHITE_SCORE = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
_COLUMNS = ["Site", "Result", "WhiteElo", "BlackElo", "Termination", "TimeControl", "movetext"]
_COMMENT = re.compile(r"\{[^}]*\}")
_MOVE_NUMBER = re.compile(r"\d+\.(\.\.)?")
_MONTH = re.compile(r"\d{4}-(0[1-9]|1[0-2])")
_SHARD = re.compile(r"data/year=(\d{4})/month=(\d{2})/.+\.parquet")
_DOWNLOAD_ATTEMPTS = 5
_RETRY_SECONDS = 30
_COUNTS = ("games", "kept", "decontaminated", "unparsed", "val_games")


def san_moves(movetext: str) -> list[str]:
    """
    Returns SAN moves of a Lichess movetext, in order, without:
    
    comments, move numbers, NAGs, annotation glyphs or the result.
    """
    
    moves = []
    for token in _COMMENT.sub(" ", movetext).split():
        if _MOVE_NUMBER.fullmatch(token) or token in _WHITE_SCORE or token == "*" or token.startswith("$"):
            continue
        moves.append(token.rstrip("?!"))
    return moves


def game_positions(
    movetext: str,
    result: str,
    *,
    positions: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns 'positions' positions of the game as (boards, values).
    boards is (k, 67) uint8 token ids, values is (k,) the respective results for the side to move (1.0 / 0.5 / 0.0).
    
    Note: k = min(positions, moves) positions are drawn by rng (among positions that are not the final one of the game), without replacement.
    Note: an illegal move anywhere will raise ValueError (the whole movetext is replayed).
    """

    if positions <= 0:
        raise ValueError(f"positions must be > 0, received: {positions}")
    if result not in _WHITE_SCORE.keys():
        raise ValueError(f"result must be '1-0', '1/2-1/2' or '0-1', received: {result!r}")

    moves = san_moves(movetext)
    chosen = set(rng.sample(range(len(moves)), min(positions, len(moves))))
    white_score = _WHITE_SCORE[result]
    board = chess.Board()
    boards: list[list[int]] = []
    values: list[float] = []

    for ply, san in enumerate(moves):
        if ply in chosen:
            boards.append(encode_fen(board.fen()))
            values.append(white_score if board.turn == chess.WHITE else 1.0 - white_score)
        board.push_san(san)
    
    return np.array(boards, dtype=np.uint8).reshape(-1, BOARD_TOKENS), np.array(values, dtype=np.float32)


def _estimated_seconds(time_control: str | None) -> int:
    """
    Current Lichess formula for estimated seconds of a match with specific time-control:
    
    estimated = (base time) + 40*(increment).
    """
    
    if time_control is None or time_control == "-":
        return 0
    base, increment = time_control.split("+")
    
    return int(base) + 40 * int(increment)


def select_games(
    games: pa.Table | pa.RecordBatch,
    *,
    min_elo: int,
    min_seconds: int,
) -> list[tuple[str, str, str]]:
    """
    Returns (site, result, movetext), of the games that satisfy: 
    
    1. game ended normally with a result.
    2. game was played between two players rated at least min_elo.
    3. game is estimated to have lasted at least min_seconds.
    """

    columns = [games.column(name).to_pylist() for name in _COLUMNS]
    
    return [
        (site, result, movetext)
        for site, result, white_elo, black_elo, termination, time_control, movetext in zip(*columns)
        if termination == "Normal" and result in _WHITE_SCORE and white_elo is not None and black_elo is not None
        and min(white_elo, black_elo) >= min_elo and _estimated_seconds(time_control) >= min_seconds
    ]


def _game_id(site: str) -> str:
    """Returns the id of a Lichess game from its URL"""

    prefix = "https://lichess.org/"
    if not site.startswith(prefix) or site == prefix:
        raise ValueError(f"site must be a lichess.org game URL, received: {site!r}")

    return site.removeprefix(prefix)


def is_val_game(game_id: str, *, per_mille: int) -> bool:
    """sha256 of the game id (first 8 bytes big-endian, mod 1000 < per_mille) determines if the game goes to val"""

    digest = hashlib.sha256(game_id.encode("utf-8")).digest()

    return int.from_bytes(digest[:8], "big") % 1000 < per_mille


def puzzle_prefixes(path: Path) -> dict[int, frozenset[tuple[str, ...]]]:
    """
    Returns {length: sans} the opening SAN moves for each puzzle's source game, out of Google Deepmind's 'puzzles.csv'.
    
    Note: puzzles returned are sorted by length.
    """
    
    groups: dict[int, set[tuple[str, ...]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            game = chess.pgn.read_game(io.StringIO(row["PGN"]))
            if game is None or game.errors:
                raise ValueError(f"puzzle PGNs must replay, received: {row['PuzzleId']}")
            board, sans = game.board(), []
            for move in game.mainline_moves():
                sans.append(board.san(move))
                board.push(move)
            sans.append(board.san(board.parse_uci(row["Moves"].split()[0])))
            groups.setdefault(len(sans), set()).add(tuple(sans))
    
    return {length: frozenset(group) for length, group in sorted(groups.items())}


def opens_like_a_puzzle(moves: Sequence[str], puzzles: PuzzlePrefixes) -> bool:
    """Returns whether a game's SAN moves begin with the moves of a puzzle's source game, puzzles must be sorted by length"""

    for length, group in puzzles.items():
        if length > len(moves):
            return False
        if tuple(moves[:length]) in group:
            return True

    return False


class ConvertedShard(NamedTuple):
    """One shard's positions per split and its game counts"""

    train: tuple[np.ndarray, np.ndarray]
    val: tuple[np.ndarray, np.ndarray]
    games: int
    kept: int
    decontaminated: int
    unparsed: int
    val_games: int


def _stack(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenates a split's (boards, values) parts, returns (0, 67) uint8 boards and (0,) float32 values"""

    if not parts:
        return np.zeros((0, BOARD_TOKENS), dtype=np.uint8), np.zeros(0, dtype=np.float32)

    return np.concatenate([boards for boards, _ in parts]), np.concatenate([values for _, values in parts])


def convert_shard(
    path: Path,
    *,
    min_elo: int,
    min_seconds: int,
    positions_per_game: int,
    val_per_mille: int,
    puzzles: PuzzlePrefixes | None = None,
) -> ConvertedShard:
    """
    Returns the positions of the selected games of one parquet shard, each game routed whole to train or val by is_val_game.

    Note: a game whose movetext does not replay (e.g: illegal move was played) is skipped and counted as unparsed.
    Note: with puzzles - a game that opens like a puzzle is dropped before it is replayed, and counted as decontaminated.
    """

    splits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": []}
    games = kept = decontaminated = unparsed = val_games = 0

    for batch in parquet.ParquetFile(path).iter_batches(batch_size=16_384, columns=_COLUMNS):
        games += batch.num_rows
        selected = select_games(batch, min_elo=min_elo, min_seconds=min_seconds)
        kept += len(selected)
        for site, result, movetext in selected:
            gid = _game_id(site)
            if puzzles and opens_like_a_puzzle(san_moves(movetext), puzzles):
                decontaminated += 1
                continue
            try:
                positions = game_positions(movetext, result, positions=positions_per_game, rng=random.Random(gid))
            except ValueError:
                unparsed += 1
                continue
            split = "val" if is_val_game(gid, per_mille=val_per_mille) else "train"
            val_games += split == "val"
            splits[split].append(positions)

    return ConvertedShard(_stack(splits["train"]), _stack(splits["val"]), games, kept, decontaminated, unparsed, val_games)


def download_shard(source: str, download_dir: Path) -> Path:
    """
    Downloads one shard of the revision into download_dir, returns its path.
    """

    def fetch() -> Path:
        return Path(hf_hub_download(REPO, source, repo_type="dataset", revision=REVISION, local_dir=download_dir))

    for attempt in range(_DOWNLOAD_ATTEMPTS - 1):
        try:
            return fetch()
        except OSError:
            time.sleep(_RETRY_SECONDS * 2 ** attempt)

    return fetch()


_puzzles: PuzzlePrefixes | None = None

def _init_worker(puzzles: PuzzlePrefixes | None) -> None:
    global _puzzles

    _puzzles = puzzles


def _part_path(parts: Path, index: int) -> Path:
    """Returns the part file of source 'index'"""

    return parts / f"{index:06d}.npz"


def _convert_part(
    task: tuple[int, str],
    *,
    parts: Path,
    download_dir: Path | None,
    keep_shards: bool,
    **settings: int,
) -> None:
    """
    Converts source 'index' into its part file: a local parquet path,
    or with download_dir a repository path, downloaded there first and deleted afterwards unless keep_shards.
    """

    index, source = task
    if download_dir is None:
        shard = convert_shard(Path(source), puzzles=_puzzles, **settings)
    else:
        path = download_shard(source, download_dir)
        try:
            shard = convert_shard(path, puzzles=_puzzles, **settings)
        finally:
            if not keep_shards:
                path.unlink(missing_ok=True)

    final = _part_path(parts, index)
    tmp = final.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(
                f,
                train_boards=shard.train[0],
                train_values=shard.train[1],
                val_boards=shard.val[0],
                val_values=shard.val[1],
                counts=np.array([getattr(shard, name) for name in _COUNTS], dtype=np.int64),
            )
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)


def _check_parts(parts: Path, settings: dict) -> None:
    """Starts parts with a settings.json, or checks that a rerun keeps the settings the parts were converted with"""

    parts.mkdir(parents=True, exist_ok=True)
    path = parts / "settings.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(key for key in stored.keys() | settings.keys() if stored.get(key) != settings.get(key))
        if changed:
            raise ValueError(f"a rerun must keep the settings of the parts in {parts}, received: {changed}")
    else:
        path.write_text(json.dumps(settings), encoding="utf-8")


def _sha256(path: Path) -> str:
    """Returns the sha256 hex digest of a file"""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(
    sources: Sequence[str],
    out_dir: Path,
    *,
    min_elo: int,
    min_seconds: int,
    positions_per_game: int,
    val_per_mille: int,
    num_workers: int,
    puzzles: Path | None = None,
    download_dir: Path | None = None,
    keep_shards: bool = False,
) -> dict:
    """
    Converts each shard into a part under out_dir/parts,
    then writes train, val and meta.json in the board-value format from the parts in source order, returns the meta.

    Note: a rerun with the same settings converts only the shards without a part, so an interrupted conversion resumes,
    the parts are deleted once meta.json is written.
    """

    if not sources:
        raise ValueError(f"sources must name at least one shard, received: {list(sources)}")
    if not 0 < val_per_mille < 1000:
        raise ValueError(f"val_per_mille must be in [1, 999], received: {val_per_mille}")
    if positions_per_game <= 0:
        raise ValueError(f"positions_per_game must be > 0, received: {positions_per_game}")
    if num_workers <= 0:
        raise ValueError(f"num_workers must be > 0, received: {num_workers}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)
    parts = out_dir / "parts"
    settings = {
        "sources": list(sources),
        "min_elo": min_elo,
        "min_seconds": min_seconds,
        "positions_per_game": positions_per_game,
        "val_per_mille": val_per_mille,
        "puzzles_sha256": None if puzzles is None else _sha256(puzzles),
    }
    _check_parts(parts, settings)

    prefixes = None if puzzles is None else puzzle_prefixes(puzzles)
    pending = [(i, source) for i, source in enumerate(sources) if not _part_path(parts, i).exists()]
    convert = partial(
        _convert_part,
        parts=parts,
        download_dir=download_dir,
        keep_shards=keep_shards,
        min_elo=min_elo,
        min_seconds=min_seconds,
        positions_per_game=positions_per_game,
        val_per_mille=val_per_mille,
    )
    with Pool(num_workers, initializer=_init_worker, initargs=(prefixes,)) as pool:
        for _ in pool.imap_unordered(convert, pending):
            pass

    counts = np.zeros(len(_COUNTS), dtype=np.int64)

    def chunks(split: str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        nonlocal counts
        for i in range(len(sources)):
            with np.load(_part_path(parts, i)) as part:
                if split == "train":
                    counts += part["counts"]
                yield part[f"{split}_boards"], part[f"{split}_values"]

    train_positions = write_board_split(out_dir, "train", chunks("train"))
    val_positions = write_board_split(out_dir, "val", chunks("val"))
    games, kept, decontaminated, unparsed, val_games = (int(count) for count in counts)

    meta = write_board_meta(
        out_dir,
        source=f"{REPO}@{REVISION}",
        train_positions=train_positions,
        val_positions=val_positions,
        value=VALUE,
        shards=list(sources),
        min_elo=min_elo,
        min_seconds=min_seconds,
        positions_per_game=positions_per_game,
        val_per_mille=val_per_mille,
        split_key="sha256 of the game id, first 8 bytes big-endian, mod 1000",
        puzzles_sha256=settings["puzzles_sha256"],
        games_read=games,
        games_kept=kept,
        games_decontaminated=decontaminated,
        games_unparsed=unparsed,
        train_games=kept - decontaminated - unparsed - val_games,
        val_games=val_games,
    )
    shutil.rmtree(parts)

    return meta


def shard_order(paths: Sequence[str]) -> list[str]:
    """Returns repository shard paths interleaved across months: shard k of a month with n shards sorts at k / n, then by month"""

    months: dict[str, list[str]] = {}
    for path in sorted(paths):
        match = _SHARD.fullmatch(path)
        if match is None:
            raise ValueError(f"paths must be data/year=YYYY/month=MM/*.parquet, received: {path!r}")
        months.setdefault(f"{match.group(1)}-{match.group(2)}", []).append(path)

    keyed = [(k / len(shards), month, path) for month, shards in months.items() for k, path in enumerate(shards)]

    return [path for _, _, path in sorted(keyed)]


def _list_shards(first_month: str, last_month: str) -> list[str]:
    """Returns the repository paths of the parquet shards of first_month..last_month (YYYY-MM, inclusive), sorted"""

    shards = []
    for path in HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION):
        match = _SHARD.fullmatch(path)
        if match is not None and first_month <= f"{match.group(1)}-{match.group(2)}" <= last_month:
            shards.append(path)

    return sorted(shards)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Lichess rated games into board positions labeled with the result for the side to move.")
    parser.add_argument("--first-month", default="2013-01", help="first month of games to read, YYYY-MM")
    parser.add_argument("--last-month", default="2025-09", help="last month of games to read, YYYY-MM, inclusive")
    parser.add_argument("--min-elo", type=int, default=2000, help="minimum rating of both players")
    parser.add_argument("--min-seconds", type=int, default=180, help="minimum estimated duration, base + 40 * increment seconds")
    parser.add_argument("--positions-per-game", type=int, default=2, help="positions drawn from each kept game")
    parser.add_argument("--val-per-mille", type=int, default=1, help="share of games routed to val, per thousand")
    parser.add_argument("--max-shards", type=int, default=None, help="convert only the first shards of the interleaved order (smoke runs)")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(), help="conversion worker processes")
    parser.add_argument("--download-dir", type=Path, default=DATASETS_DIR / "lichess-shards", help="where shards are downloaded")
    parser.add_argument("--keep-shards", action="store_true", help="keep each downloaded shard after converting it")
    parser.add_argument("--out-dir", type=Path, default=DATASETS_DIR / "lichess-elo2000", help="output directory")
    parser.add_argument("--puzzles", type=Path, default=DATASETS_DIR / "chessbench" / "puzzles.csv",
                        help="DeepMind's puzzles.csv, whose source games are dropped")
    args = parser.parse_args(argv)

    for flag, month in (("--first-month", args.first_month), ("--last-month", args.last_month)):
        if not _MONTH.fullmatch(month):
            parser.error(f"{flag} must be YYYY-MM, received: {month}")
    if args.first_month > args.last_month:
        parser.error(f"--first-month must not come after --last-month, received: {args.first_month} > {args.last_month}")
    if args.min_elo < 0:
        parser.error(f"--min-elo must be >= 0, received: {args.min_elo}")
    if args.min_seconds < 0:
        parser.error(f"--min-seconds must be >= 0, received: {args.min_seconds}")
    if args.positions_per_game <= 0:
        parser.error(f"--positions-per-game must be > 0, received: {args.positions_per_game}")
    if not 0 < args.val_per_mille < 1000:
        parser.error(f"--val-per-mille must be in [1, 999], received: {args.val_per_mille}")
    if args.max_shards is not None and args.max_shards <= 0:
        parser.error(f"--max-shards must be > 0, received: {args.max_shards}")
    if args.num_workers is None or args.num_workers <= 0:
        parser.error(f"--num-workers must be > 0, received: {args.num_workers}")
    if not args.puzzles.is_file():
        parser.error(f"--puzzles must name DeepMind's puzzles.csv, received: {args.puzzles}")

    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    sources = shard_order(_list_shards(args.first_month, args.last_month))[:args.max_shards]
    meta = prepare(
        sources,
        args.out_dir,
        min_elo=args.min_elo,
        min_seconds=args.min_seconds,
        positions_per_game=args.positions_per_game,
        val_per_mille=args.val_per_mille,
        num_workers=args.num_workers,
        puzzles=args.puzzles,
        download_dir=args.download_dir,
        keep_shards=args.keep_shards,
    )

    print(json.dumps(meta | {"shards": len(meta["shards"])}, indent=2))


if __name__ == "__main__":
    main()
