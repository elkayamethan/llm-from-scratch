import csv
import hashlib
import random
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import parquet

from cli.prepare_lichess import (REVISION, convert_shard, download_shard, game_positions, is_val_game, main, opens_like_a_puzzle, prepare,
                                puzzle_prefixes, san_moves, select_games, shard_order)
from data.board import BoardDataset, encode_fen, load_board_meta, write_board_meta

SCHOLARS_MATE = ("1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Qh5 { [%clk 0:02:58] } 2... Nc6 { [%clk 0:02:59] } "
                 "3. Bc4 { [%clk 0:02:57] } 3... Nf6?? { [%clk 0:02:55] } 4. Qxf7# { [%clk 0:02:56] } 1-0")
LEGALS_MATE = "1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5# 1-0"
PUZZLES = [
    {"PuzzleId": "legal", "PGN": "1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1", "Moves": "c4f7 e8e7 c3d5"},
    {"PuzzleId": "qh5", "PGN": "1. e4 e5 2. Qh5 Nc6 3. Bc4", "Moves": "g8f6 h5f7"},
    {"PuzzleId": "bc4", "PGN": "1. e4 e5 2. Bc4 Nc6 3. Qh5", "Moves": "g8f6 h5f7"},
]
SCHEMA = pa.schema([("Site", pa.string()), ("Result", pa.string()), ("WhiteElo", pa.int16()), ("BlackElo", pa.int16()),
                    ("Termination", pa.string()), ("TimeControl", pa.string()), ("movetext", pa.string())])


def _fens(sans: list[str]) -> list[str]:
    board, fens = chess.Board(), []
    for san in sans:
        fens.append(board.fen())
        board.push_san(san)
    return fens


def _movetext(seed: int, plies: int, *, annotate: bool = False) -> str:
    """A random legal game written as Lichess writes it: clock comments, and with annotate also Stockfish evals and glyphs"""
    moves_rng, notes_rng = random.Random(seed), random.Random(-seed)
    board, parts = chess.Board(), []
    for ply in range(plies):
        legal = list(board.legal_moves)
        if not legal:
            break
        move = moves_rng.choice(legal)
        number = f"{board.fullmove_number}." if board.turn == chess.WHITE else f"{board.fullmove_number}..."
        glyph = notes_rng.choice(["", "?!", "?", "??", "!"]) if annotate else ""
        evaluation = f"[%eval {notes_rng.uniform(-3, 3):.2f}] " if annotate else ""
        parts += [number, board.san(move) + glyph, f"{{ {evaluation}[%clk 0:02:{ply % 60:02d}] }}"]
        board.push(move)
    return " ".join(parts)


def _table(rows: list[dict[str, Any]]) -> pa.Table:
    defaults = {"Site": "https://lichess.org/x", "Result": "1-0", "WhiteElo": 2100, "BlackElo": 2100,
                "Termination": "Normal", "TimeControl": "180+0", "movetext": SCHOLARS_MATE}
    return pa.Table.from_pylist([defaults | row for row in rows], schema=SCHEMA)


def _write_shard(path: Path, games: list[tuple[str, str, str]]) -> Path:
    parquet.write_table(_table([{"Site": f"https://lichess.org/{gid}", "Result": result, "movetext": movetext} for gid, result, movetext in games]), path)
    return path


def _write_puzzles(path: Path, rows: list[dict[str, str]]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["PuzzleId", "Rating", "PGN", "Solution", "FEN", "Moves"], restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_san_moves_keeps_only_the_moves() -> None:
    assert san_moves(SCHOLARS_MATE) == ["e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"]
    assert san_moves("1. e4 $1 c5 $6 2. Nf3 d6 1/2-1/2") == ["e4", "c5", "Nf3", "d6"]


def test_values_are_the_result_for_the_side_to_move() -> None:
    boards, values = game_positions(SCHOLARS_MATE, "1-0", positions=10, rng=random.Random(0))
    assert boards.tolist() == [encode_fen(fen) for fen in _fens(san_moves(SCHOLARS_MATE))]
    assert values.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert game_positions(SCHOLARS_MATE, "0-1", positions=10, rng=random.Random(0))[1].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert set(game_positions(SCHOLARS_MATE, "1/2-1/2", positions=10, rng=random.Random(0))[1].tolist()) == {0.5}


def test_positions_are_drawn_without_replacement_and_kept_in_game_order() -> None:
    movetext = _movetext(1, 40)
    fens = _fens(san_moves(movetext))
    boards, _ = game_positions(movetext, "1-0", positions=5, rng=random.Random("abc"))
    plies = sorted(random.Random("abc").sample(range(len(fens)), 5))
    assert len(fens) == 40 and boards.tolist() == [encode_fen(fens[ply]) for ply in plies]


def test_annotations_never_reach_the_positions_or_values() -> None:
    plain, annotated = _movetext(7, 30), _movetext(7, 30, annotate=True)
    assert "%eval" in annotated and "?" in annotated.replace("{", "").split("}")[0]
    for a, b in zip(game_positions(plain, "0-1", positions=6, rng=random.Random("g")), game_positions(annotated, "0-1", positions=6, rng=random.Random("g"))):
        assert np.array_equal(a, b)


def test_select_games_keeps_normal_games_of_rated_players_at_blitz_or_slower() -> None:
    rows = [
        {"Site": "https://lichess.org/keep"},
        {"Site": "https://lichess.org/keep_draw", "Result": "1/2-1/2", "TimeControl": "120+2"},
        {"Site": "https://lichess.org/rapid", "TimeControl": "600+5"},
        {"Site": "https://lichess.org/at_the_limit", "TimeControl": "60+3"},
        {"Site": "https://lichess.org/flagged", "Termination": "Time forfeit"},
        {"Site": "https://lichess.org/unfinished", "Result": "*"},
        {"Site": "https://lichess.org/weaker", "BlackElo": 1999},
        {"Site": "https://lichess.org/unrated", "WhiteElo": None},
        {"Site": "https://lichess.org/bullet", "TimeControl": "120+1"},
        {"Site": "https://lichess.org/correspondence", "TimeControl": "-"},
    ]
    kept = select_games(_table(rows), min_elo=2000, min_seconds=180)
    assert [site for site, _, _ in kept] == ["https://lichess.org/keep", "https://lichess.org/keep_draw", "https://lichess.org/rapid", "https://lichess.org/at_the_limit"]


def test_is_val_game_is_a_fixed_hash_split() -> None:
    assert [is_val_game(f"g{i}", per_mille=500) for i in range(8)] == [True, True, True, False, False, False, False, True]
    assert 900 < sum(is_val_game(f"game{i}", per_mille=100) for i in range(10_000)) < 1100


def test_convert_shard_routes_each_game_whole_to_one_split(tmp_path: Path) -> None:
    games = [(f"game{i:03d}", ["1-0", "0-1", "1/2-1/2"][i % 3], _movetext(i, 20 + i)) for i in range(30)]
    games.append(("broken", "1-0", _movetext(99, 30) + " Ke9"))
    shard = convert_shard(_write_shard(tmp_path / "s.parquet", games), min_elo=2000, min_seconds=180, positions_per_game=4, val_per_mille=300)

    expected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"train": [], "val": []}
    for gid, result, movetext in games[:-1]:
        split = "val" if is_val_game(gid, per_mille=300) else "train"
        expected[split].append(game_positions(movetext, result, positions=4, rng=random.Random(gid)))
    for split, (boards, values) in (("train", shard.train), ("val", shard.val)):
        assert np.array_equal(boards, np.concatenate([b for b, _ in expected[split]]))
        assert np.array_equal(values, np.concatenate([v for _, v in expected[split]]))
    assert 0 < len(expected["val"]) < 30
    assert (shard.games, shard.kept, shard.unparsed, shard.val_games) == (31, 31, 1, len(expected["val"]))


def test_prepare_writes_shards_in_order_with_their_meta(tmp_path: Path) -> None:
    sizes = [40, 2, 2, 2]
    shards = [str(_write_shard(tmp_path / f"shard{s}.parquet", [(f"s{s}g{i}", "0-1", _movetext(100 * s + i, 16)) for i in range(n)]))
              for s, n in enumerate(sizes)]
    out = tmp_path / "out"
    meta = prepare(shards, out, min_elo=2000, min_seconds=180, positions_per_game=3, val_per_mille=250, num_workers=3)

    parts = [convert_shard(Path(s), min_elo=2000, min_seconds=180, positions_per_game=3, val_per_mille=250) for s in shards]
    train_boards = np.fromfile(out / "train_boards.bin", dtype=np.uint8).reshape(-1, 67)
    assert np.array_equal(train_boards, np.concatenate([p.train[0] for p in parts]))
    assert np.array_equal(np.fromfile(out / "val_values.bin", dtype=np.float32), np.concatenate([p.val[1] for p in parts]))
    assert meta["value"] == "game result for the side to move: 1 win, 0.5 draw, 0 loss" and meta["shards"] == shards
    assert meta["games_read"] == meta["games_kept"] == 46 and meta["train_games"] + meta["val_games"] == 46
    assert meta["train_positions"] == len(train_boards) and load_board_meta(out) == meta
    assert len(BoardDataset.from_dir(out, "val", bins=127)) == meta["val_positions"] > 0
    assert meta["games_decontaminated"] == 0 and meta["puzzles_sha256"] is None


def test_prepare_removes_a_stale_meta_before_converting(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    write_board_meta(out, source="an earlier conversion", train_positions=1, val_positions=1)
    with pytest.raises(FileNotFoundError):
        prepare([str(tmp_path / "missing.parquet")], out, min_elo=2000, min_seconds=180, positions_per_game=3, val_per_mille=5, num_workers=1)
    assert not (out / "meta.json").exists()


def test_puzzle_prefixes_are_the_source_games_opening_moves(tmp_path: Path) -> None:
    assert puzzle_prefixes(_write_puzzles(tmp_path / "puzzles.csv", PUZZLES)) == {
        6: frozenset({("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6"), ("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6")}),
        11: frozenset({("e4", "e5", "Nf3", "d6", "Bc4", "Bg4", "Nc3", "g6", "Nxe5", "Bxd1", "Bxf7+")}),
    }


def test_a_game_opens_like_a_puzzle_only_through_the_puzzles_first_move(tmp_path: Path) -> None:
    puzzles = puzzle_prefixes(_write_puzzles(tmp_path / "puzzles.csv", PUZZLES))
    assert opens_like_a_puzzle(san_moves(SCHOLARS_MATE), puzzles) and opens_like_a_puzzle(san_moves(LEGALS_MATE), puzzles)
    assert not opens_like_a_puzzle(["e4", "e5", "Qh5", "Nc6", "Bc4"], puzzles)
    assert not opens_like_a_puzzle(["e4", "e5", "Qh5", "Nc6", "Bc4", "g6", "Qf3", "Nf6"], puzzles)
    assert not opens_like_a_puzzle(["d4", "d5"], {})


def test_convert_shard_drops_the_games_that_open_like_a_puzzle(tmp_path: Path) -> None:
    puzzles = puzzle_prefixes(_write_puzzles(tmp_path / "puzzles.csv", PUZZLES))
    games = [("source", "1-0", SCHOLARS_MATE)] + [(f"game{i}", "0-1", _movetext(i, 24)) for i in range(12)]
    settings: dict[str, Any] = dict(min_elo=2000, min_seconds=180, positions_per_game=3, val_per_mille=300)
    shard = convert_shard(_write_shard(tmp_path / "s.parquet", games), **settings, puzzles=puzzles)
    rest = convert_shard(_write_shard(tmp_path / "rest.parquet", games[1:]), **settings)
    for got, expected in ((shard.train, rest.train), (shard.val, rest.val)):
        assert np.array_equal(got[0], expected[0]) and np.array_equal(got[1], expected[1])
    assert (shard.kept, shard.decontaminated, shard.unparsed) == (13, 1, 0)
    assert convert_shard(tmp_path / "s.parquet", **settings).decontaminated == 0


def test_prepare_decontaminates_in_every_worker_and_records_the_puzzles(tmp_path: Path) -> None:
    puzzles = _write_puzzles(tmp_path / "puzzles.csv", PUZZLES)
    shards = [str(_write_shard(tmp_path / f"s{s}.parquet", [(f"src{s}", "1-0", SCHOLARS_MATE), (f"s{s}g0", "0-1", _movetext(s, 20))]))
              for s in range(4)]
    meta = prepare(shards, tmp_path / "out", min_elo=2000, min_seconds=180, positions_per_game=2, val_per_mille=300, num_workers=2, puzzles=puzzles)
    assert meta["games_kept"] == 8 and meta["games_decontaminated"] == 4 and meta["train_games"] + meta["val_games"] == 4
    assert meta["puzzles_sha256"] == hashlib.sha256(puzzles.read_bytes()).hexdigest()


def test_shard_order_interleaves_the_months_in_proportion() -> None:
    def path(month: str, k: int, n: int) -> str:
        year, number = month.split("-")
        return f"data/year={year}/month={number}/train-{k:05d}-of-{n:05d}.parquet"

    expected = [path("2013-01", 0, 1), path("2024-03", 0, 4), path("2025-01", 0, 2), path("2024-03", 1, 4),
                path("2024-03", 2, 4), path("2025-01", 1, 2), path("2024-03", 3, 4)]
    assert shard_order(random.Random(0).sample(expected, len(expected))) == expected
    with pytest.raises(ValueError, match="paths must be data/year=YYYY/month=MM/"):
        shard_order(["data/train-00000.parquet"])


def test_download_shard_retries_failed_requests_then_gives_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []
    sleeps: list[float] = []

    def flaky(repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append((repo_id, filename, kwargs))
        if len(calls) < 3:
            raise OSError("connection reset")
        return str(tmp_path / filename)

    monkeypatch.setattr("cli.prepare_lichess.hf_hub_download", flaky)
    monkeypatch.setattr("cli.prepare_lichess.time.sleep", sleeps.append)
    assert download_shard("data/a.parquet", tmp_path) == tmp_path / "data/a.parquet"
    assert calls[-1] == ("Lichess/standard-chess-games", "data/a.parquet", {"repo_type": "dataset", "revision": REVISION, "local_dir": tmp_path})
    assert len(calls) == 3 and sleeps == [30, 60]

    def down(repo_id: str, filename: str, **kwargs: Any) -> str:
        calls.append((repo_id, filename, kwargs))
        raise OSError("503 Service Unavailable")

    calls.clear()
    sleeps.clear()
    monkeypatch.setattr("cli.prepare_lichess.hf_hub_download", down)
    with pytest.raises(OSError, match="503"):
        download_shard("data/a.parquet", tmp_path)
    assert len(calls) == 5 and sleeps == [30, 60, 120, 240]


def test_prepare_resumes_from_the_converted_shards(tmp_path: Path) -> None:
    shards = [_write_shard(tmp_path / f"s{s}.parquet", [(f"s{s}g{i}", "1-0", _movetext(10 * s + i, 12)) for i in range(3)]) for s in range(4)]
    late = tmp_path / "late.parquet"
    sources = [str(shards[0]), str(shards[1]), str(late), str(shards[2]), str(shards[3])]
    settings: dict[str, Any] = dict(min_elo=2000, min_seconds=180, positions_per_game=2, val_per_mille=300)
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        prepare(sources, out, **settings, num_workers=1)
    assert not (out / "meta.json").exists()

    _write_shard(late, [("lateg0", "0-1", _movetext(77, 12))])
    expected = [convert_shard(Path(s), **settings) for s in sources]
    for shard in shards[:2]:
        shard.unlink()
    meta = prepare(sources, out, **settings, num_workers=2)
    assert np.array_equal(np.fromfile(out / "train_boards.bin", dtype=np.uint8).reshape(-1, 67), np.concatenate([e.train[0] for e in expected]))
    assert np.array_equal(np.fromfile(out / "val_values.bin", dtype=np.float32), np.concatenate([e.val[1] for e in expected]))
    assert meta["games_read"] == 13 and meta["train_positions"] + meta["val_positions"] == 26 and not (out / "parts").exists()


def test_prepare_refuses_parts_from_other_settings(tmp_path: Path) -> None:
    sources = [str(_write_shard(tmp_path / "s.parquet", [("g0", "1-0", SCHOLARS_MATE)])), str(tmp_path / "missing.parquet")]
    settings: dict[str, Any] = dict(min_elo=2000, min_seconds=180, val_per_mille=300, num_workers=1)
    with pytest.raises(FileNotFoundError):
        prepare(sources, tmp_path / "out", positions_per_game=2, **settings)
    with pytest.raises(ValueError, match=r"a rerun must keep the settings of the parts in .*parts, received: \['positions_per_game'\]"):
        prepare(sources, tmp_path / "out", positions_per_game=3, **settings)
    with pytest.raises(ValueError, match=r"received: \['puzzles_sha256'\]"):
        prepare(sources, tmp_path / "out", positions_per_game=2, puzzles=_write_puzzles(tmp_path / "puzzles.csv", PUZZLES), **settings)


@pytest.mark.parametrize("argv, message", [
    (["--positions-per-game", "0"], "--positions-per-game must be > 0, received: 0"),
    (["--val-per-mille", "1000"], "--val-per-mille must be in [1, 999], received: 1000"),
    (["--first-month", "2025-13"], "--first-month must be YYYY-MM, received: 2025-13"),
    (["--first-month", "2025-05", "--last-month", "2025-01"], "--first-month must not come after --last-month, received: 2025-05 > 2025-01"),
    (["--min-elo", "-1"], "--min-elo must be >= 0, received: -1"),
    (["--puzzles", "no-such-puzzles.csv"], "--puzzles must name DeepMind's puzzles.csv, received: no-such-puzzles.csv"),
])
def test_main_rejects_invalid_arguments(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(argv)
    assert message in capsys.readouterr().err
