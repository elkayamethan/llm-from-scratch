import csv
import json
import math
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch
from torch.optim import AdamW

from architecture.models import GPT, ChessNet
from cli.eval_chess import main
from common.checkpoint import save_checkpoint
from common.config.schemas import ChessConfig, GPTConfig, RunConfig, TrainingConfig
from data.board import encode_fen, write_board_meta, write_board_split
from chess_engine import Mover, elo_difference, play_game, play_match, positions_in, puzzle_board, solves_puzzle

SCHOLAR_PGN = "1. e4 e5 2. Bc4 Nc6 3. Qh5"
TWO_ROOKS_PGN = '[SetUp "1"]\n[FEN "7k/5ppp/8/8/8/8/5PPP/RR4K1 b - - 0 1"]\n\n*'
ROOK_PGN = '[SetUp "1"]\n[FEN "4k2r/8/8/8/8/8/8/R5K1 b - - 0 1"]\n\n*'
MATE_IN_ONE_OPENING = '[SetUp "1"]\n[FEN "7k/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"]\n\n*\n'
ROOK_UP_OPENING, QUEEN_UP_OPENING = "4k3/7p/8/8/8/8/8/R3K3 w - - 98 80", "4k3/8/8/8/8/8/8/Q3K3 w - - 98 80"
ROOK_UP_DRAWN, QUEEN_UP_DRAWN = "5k2/7p/8/8/8/8/5K2/R7 w - - 100 81", "5k2/8/8/8/8/8/5K2/Q7 w - - 100 81"


def _scripted(moves: list[str]) -> Mover:
    queue = iter(moves)
    return lambda board: chess.Move.from_uci(next(queue))


def test_puzzle_board_is_after_the_opponents_move() -> None:
    board = puzzle_board(SCHOLAR_PGN, ["g8f6", "h5f7"])
    assert board.fen() == "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


def test_puzzle_is_solved_by_the_solution_or_any_mate() -> None:
    assert solves_puzzle(SCHOLAR_PGN, ["g8f6", "h5f7"], _scripted(["h5f7"]))
    assert not solves_puzzle(SCHOLAR_PGN, ["g8f6", "h5f7"], _scripted(["h5h4"]))
    assert solves_puzzle(TWO_ROOKS_PGN, ["h8g8", "a1a8"], _scripted(["b1b8"]))
    assert not solves_puzzle(TWO_ROOKS_PGN, ["h8g8", "a1a8"], _scripted(["a1a7"]))


def test_puzzle_needs_every_solver_move() -> None:
    moves = ["e8d8", "a1a8", "d8e7", "a8h8"]
    pgn = '[SetUp "1"]\n[FEN "4k2r/8/8/8/8/8/8/R5K1 b - - 0 1"]\n\n*'
    assert solves_puzzle(pgn, moves, _scripted(["a1a8", "a8h8"]))
    assert not solves_puzzle(pgn, moves, _scripted(["a1a8", "a8a7"]))


def test_positions_in_ignores_the_halfmove_clock() -> None:
    fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 3 30"]
    boards = np.array([encode_fen(fens[0]), encode_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 9 31")], dtype=np.uint8)
    queries = fens + ["6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 3 30", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w Kkq - 0 1"]
    assert positions_in(boards, queries, chunk_size=1).tolist() == [True, True, False, False]


def test_positions_in_tells_squares_and_the_en_passant_file_apart() -> None:
    en_passant = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
    boards = np.array([encode_fen(en_passant), encode_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")], dtype=np.uint8)
    queries = [en_passant, en_passant.replace(" f6 ", " - "), "6k1/5ppp/8/8/8/8/5PPP/1R4K1 w - - 0 1"]
    assert positions_in(boards, queries).tolist() == [True, False, False]


def test_play_game_scores_checkmate_and_adjudicates_long_games() -> None:
    fools = play_game(_scripted(["f2f3", "g2g4"]), _scripted(["e7e5", "d8h4"]), chess.Board())
    assert fools == "0-1"
    first = lambda board: next(iter(board.legal_moves))
    assert play_game(first, first, chess.Board(), max_plies=6) == "1/2-1/2"


def test_play_game_plays_max_plies_more_on_the_board_it_is_given() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    first = lambda board: next(iter(board.legal_moves))
    assert play_game(first, first, board, max_plies=6) == "1/2-1/2" and board.ply() == 8


def test_play_game_ends_at_a_third_occurrence() -> None:
    board = chess.Board("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1")
    white, black = _scripted(["d1d2", "d2d1"] * 2), _scripted(["a8b8", "b8a8"] * 2)
    assert play_game(white, black, board) == "1/2-1/2" and board.ply() == 8


def _mate_or_first(board: chess.Board) -> chess.Move:
    for move in board.legal_moves:
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return move
    return next(iter(board.legal_moves))


def _king_move(board: chess.Board) -> chess.Move:
    return next(m for m in board.legal_moves if board.piece_type_at(m.from_square) == chess.KING)


def test_play_match_returns_both_colors_games_with_the_rule_that_ended_them() -> None:
    white_mates_in_one = chess.Board("7k/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    games = play_match(_mate_or_first, _king_move, [white_mates_in_one], max_plies=2)
    assert [(g.engine_white, g.result, g.termination) for g in games] == [(True, "1-0", "checkmate"), (False, "1/2-1/2", "max_plies")]
    assert games[0].board.fen() == "R6k/5ppp/8/8/8/8/5PPP/6K1 b - - 1 1" and white_mates_in_one.ply() == 0


def test_elo_difference() -> None:
    assert elo_difference(50, 0, 50)[0] == pytest.approx(0.0)
    assert elo_difference(75, 0, 25)[0] == pytest.approx(400 * math.log10(3))
    assert elo_difference(25, 50, 25)[0] == pytest.approx(0.0)
    assert elo_difference(300, 0, 300)[1] < elo_difference(30, 0, 30)[1]
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        elo_difference(10, 0, 0)


def test_elo_margin_counts_draws_and_stays_finite_near_a_sweep() -> None:
    assert elo_difference(50, 0, 50)[1] == pytest.approx(68.99, abs=0.01)
    assert elo_difference(25, 50, 25)[1] == pytest.approx(48.46, abs=0.01)
    assert math.isfinite(elo_difference(99, 0, 1)[1])
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        elo_difference(0, 0, 10)
    with pytest.raises(ValueError, match="games must be > 0, received: 0"):
        elo_difference(0, 0, 0)


def _cfg() -> ChessConfig:
    return ChessConfig(architecture="chess", context_length=67, embedding_dim=32, n_heads=4, n_transformer_layers=2,
                       ffn_dim=64, vocab_size=139, value_bins=15, attention_impl="manual")


def _checkpoint(path: Path, tiny_train_cfg: TrainingConfig, seed: int) -> Path:
    """A fresh ChessNet's value head is zero, so it scores every position 0.5: it plays a mate when it has one, else its first legal move."""
    torch.manual_seed(seed)
    model = ChessNet(_cfg())
    run_cfg = RunConfig(run_name="c", seed=1, data_dir=path.parent, checkpoint_dir=path.parent, model=_cfg(), training=tiny_train_cfg)
    save_checkpoint(path, model=model, optimizer=AdamW(model.parameters()), global_step=0, epoch=0, run_cfg=run_cfg)
    return path


def test_puzzles_cli_reports_accuracy_and_overlap(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = _checkpoint(tmp_path / "c.pt", tiny_train_cfg, seed=0)
    with open(tmp_path / "puzzles.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PuzzleId", "Rating", "PGN", "Solution", "FEN", "Moves"])
        writer.writerow(["a", "600", SCHOLAR_PGN, "", "", "g8f6 h5f7"])
        writer.writerow(["b", "1700", TWO_ROOKS_PGN, "", "", "h8g8 a1a8"])
    seen = puzzle_board(SCHOLAR_PGN, ["g8f6", "h5f7"]).fen()
    write_board_split(tmp_path / "data", "train", [(np.array([encode_fen(seen)], dtype=np.uint8), np.array([0.9]))])
    write_board_meta(tmp_path / "data", source="unit", train_positions=1, val_positions=0)

    main(["--checkpoint", str(checkpoint), "--device", "cpu", "puzzles", "--puzzles", str(tmp_path / "puzzles.csv"), "--data-dir", str(tmp_path / "data")])
    report = json.loads(capsys.readouterr().out)
    assert report["puzzles"] == 2 and report["accuracy"] == 1.0 and report["seen_in_training"] == 0.5
    assert report["by_rating"] == {"500-999": 1.0, "1500-1999": 1.0} and report["accuracy_unseen"] == 1.0


def test_puzzles_cli_scores_a_failure_by_band_within_the_limit(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = _checkpoint(tmp_path / "c.pt", tiny_train_cfg, seed=0)
    rook_moves = "e8d8 a1a8 d8e7 a8h8"
    with open(tmp_path / "puzzles.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PuzzleId", "Rating", "PGN", "Solution", "FEN", "Moves"])
        writer.writerow(["a", "1999", TWO_ROOKS_PGN, "", "", "h8g8 a1a8"])
        writer.writerow(["b", "1500", ROOK_PGN, "", "", rook_moves])
        writer.writerow(["c", "2000", SCHOLAR_PGN, "", "", "g8f6 h5f7"])
        writer.writerow(["d", "600", ROOK_PGN, "", "", rook_moves])
    seen = puzzle_board(ROOK_PGN, rook_moves.split()).fen()
    write_board_split(tmp_path / "data", "train", [(np.array([encode_fen(seen)], dtype=np.uint8), np.array([0.5]))])
    write_board_meta(tmp_path / "data", source="unit", train_positions=1, val_positions=0)

    main(["--checkpoint", str(checkpoint), "--device", "cpu", "puzzles", "--puzzles", str(tmp_path / "puzzles.csv"),
          "--limit", "3", "--data-dir", str(tmp_path / "data")])
    report = json.loads(capsys.readouterr().out)
    assert report["puzzles"] == 3 and report["accuracy"] == pytest.approx(2 / 3)
    assert report["by_rating"] == {"1500-1999": 0.5, "2000-2499": 1.0}
    assert report["seen_in_training"] == pytest.approx(1 / 3) and report["accuracy_unseen"] == 1.0
    assert report["settings"] == {"checkpoint": str(checkpoint), "device": "cpu", "depth": 1, "mode": "puzzles",
                                  "puzzles": str(tmp_path / "puzzles.csv"), "limit": 3, "data_dir": str(tmp_path / "data")}


def test_match_cli_plays_another_checkpoint(tmp_path: Path, tiny_model_cfg: GPTConfig, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    engine, opponent = _checkpoint(tmp_path / "a.pt", tiny_train_cfg, seed=0), _checkpoint(tmp_path / "b.pt", tiny_train_cfg, seed=1)
    (tmp_path / "openings.pgn").write_text(MATE_IN_ONE_OPENING, encoding="utf-8")
    args = ["--games", "2", "--max-plies", "1", "--openings", str(tmp_path / "openings.pgn")]
    main(["--checkpoint", str(engine), "--device", "cpu", "match", "--opponent", str(opponent), "--opponent-depth", "2", *args])
    report = json.loads(capsys.readouterr().out)
    assert report["opponent"] == str(opponent) and report["opponent_depth"] == 2
    assert (report["wins"], report["draws"], report["losses"]) == (1, 0, 1) and report["elo_difference"] == 0

    gpt = GPT(tiny_model_cfg)
    gpt_run_cfg = RunConfig(run_name="g", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=tiny_model_cfg, training=tiny_train_cfg)
    save_checkpoint(tmp_path / "g.pt", model=gpt, optimizer=AdamW(gpt.parameters()), global_step=0, epoch=0, run_cfg=gpt_run_cfg)
    with pytest.raises(ValueError, match="checkpoint must hold a chess model, received: GPTConfig"):
        main(["--checkpoint", str(engine), "--device", "cpu", "match", "--opponent", str(tmp_path / "g.pt"), *args])


def test_match_cli_plays_each_side_at_its_own_depth(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    """At depth 1 white plays Rxa3, its first legal move, which allows Re1#; at depth 2 it plays Rf2."""
    engine, opponent = _checkpoint(tmp_path / "a.pt", tiny_train_cfg, seed=0), _checkpoint(tmp_path / "b.pt", tiny_train_cfg, seed=1)
    (tmp_path / "openings.pgn").write_text('[SetUp "1"]\n[FEN "4r1k1/5ppp/8/8/8/p7/R5PP/7K w - - 0 1"]\n\n*\n', encoding="utf-8")
    args = ["--opponent", str(opponent), "--games", "2", "--max-plies", "2", "--openings", str(tmp_path / "openings.pgn")]

    main(["--checkpoint", str(engine), "--device", "cpu", "match", "--opponent-depth", "2", *args])
    report = json.loads(capsys.readouterr().out)
    assert (report["wins"], report["draws"], report["losses"], report["opponent_depth"]) == (0, 1, 1, 2)

    main(["--checkpoint", str(engine), "--device", "cpu", "--depth", "2", "match", *args])
    report = json.loads(capsys.readouterr().out)
    assert (report["wins"], report["draws"], report["losses"], report["opponent_depth"]) == (0, 2, 0, 2)
    assert report["draws_by"] == {"stalemate": 0, "insufficient_material": 0, "threefold_repetition": 0, "fifty_moves": 0, "max_plies": 2}


_FAKE_STOCKFISH = """
import sys
import chess


def mates(board, move):
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def score(board, limited):
    if limited or board.move_stack or board.halfmove_clock:
        return "cp 0"
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    lead = sum(values[p.piece_type] * (1 if p.color == board.turn else -1) for p in board.piece_map().values())
    return f"mate {5 if lead > 0 else -5}" if abs(lead) >= 9 else f"cp {100 * lead}"


board, limited, elo = chess.Board(), False, 1320
while line := sys.stdin.readline():
    tokens = line.split()
    if tokens == ["uci"]:
        print("id name fake", "option name UCI_LimitStrength type check default false",
              "option name UCI_Elo type spin default 1320 min 1320 max 3190", "uciok", sep="\\n", flush=True)
    elif tokens == ["isready"]:
        print("readyok", flush=True)
    elif tokens[:3] == ["setoption", "name", "UCI_LimitStrength"]:
        limited = tokens[4] == "true"
    elif tokens[:3] == ["setoption", "name", "UCI_Elo"]:
        elo = int(tokens[4])
    elif tokens[:1] == ["position"]:
        board = chess.Board() if tokens[1] == "startpos" else chess.Board(" ".join(tokens[2:8]))
        for move in tokens[tokens.index("moves") + 1:] if "moves" in tokens else []:
            board.push_uci(move)
    elif tokens[:1] == ["go"]:
        moves = list(board.legal_moves)
        strong = not limited or elo >= 2000
        depth = tokens[tokens.index("depth") + 1] if "depth" in tokens else "1"
        print(f"info depth {depth} score {score(board, limited)}", flush=True)
        best = next((m for m in moves if strong and mates(board, m)), moves[0]) if moves else None
        print(f"bestmove {best.uci() if best else '(none)'}", flush=True)
    elif tokens == ["quit"]:
        break
"""


def _stand_in_stockfish(tmp_path: Path) -> Path:
    """
    A UCI engine that mates when it can only at full strength or from UCI_Elo 2000, else it plays its first legal move.

    Note: its score is the material lead of the side to move (x100, or a mate in 5 from a queen up), but only at full strength
    and for a position sent with no moves and a zero halfmove clock; otherwise it is 0, as a draw-aware or weakened search would see it.
    """

    stockfish = tmp_path / "stockfish"
    stockfish.write_text(f"#!{sys.executable}\n{_FAKE_STOCKFISH}", encoding="utf-8")
    stockfish.chmod(0o755)
    return stockfish


def test_match_cli_climbs_a_stockfish_ladder(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    engine = _checkpoint(tmp_path / "a.pt", tiny_train_cfg, seed=0)
    stockfish = _stand_in_stockfish(tmp_path)
    (tmp_path / "openings.pgn").write_text(MATE_IN_ONE_OPENING, encoding="utf-8")
    args = ["--checkpoint", str(engine), "--device", "cpu", "match", "--stockfish", str(stockfish),
            "--games", "2", "--max-plies", "1", "--openings", str(tmp_path / "openings.pgn")]

    with pytest.raises(SystemExit):
        main(args)
    assert "--elo goes with --stockfish and only with it, received: --elo None" in capsys.readouterr().err

    main([*args, "--elo", "1500", "2500", "--pgn", str(tmp_path / "games.pgn")])
    report = json.loads(capsys.readouterr().out)
    assert report["stockfish"] == str(stockfish)
    levels = [(level["elo"], level["wins"], level["draws"], level["losses"], level["elo_estimate"]) for level in report["levels"]]
    assert levels == [(1500, 1, 1, 0, 1691), (2500, 1, 0, 1, 2500)]
    settings = {key: report["settings"][key] for key in ("checkpoint", "device", "elo", "movetime", "games", "seed", "max_plies", "openings")}
    assert settings == {"checkpoint": str(engine), "device": "cpu", "elo": [1500, 2500], "movetime": 0.1, "games": 2, "seed": 0,
                        "max_plies": 1, "openings": str(tmp_path / "openings.pgn")}

    with open(tmp_path / "games.pgn", encoding="utf-8") as f:
        games = list(iter(lambda: chess.pgn.read_game(f), None))
    stockfish_white = [(g.headers["White"].startswith("Stockfish"), g.headers["Result"], g.headers["Termination"]) for g in games]
    assert stockfish_white == [(False, "1-0", "checkmate"), (True, "1/2-1/2", "max_plies"), (False, "1-0", "checkmate"), (True, "1-0", "checkmate")]


@pytest.mark.parametrize("extra, depth, won, estimate", [([], 20, 2, 1691), (["--won-cp", "401", "--eval-depth", "12"], 12, 1, 1589)])
def test_ladder_evaluates_drawn_positions_and_counts_won_draws_as_wins(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str],
                                                                       extra: list[str], depth: int, won: int, estimate: int) -> None:
    """Every game goes Kf2 Kf8 and draws by the fifty-move rule, with white a rook up for a pawn (+400) or a queen up (a mate)."""
    engine = _checkpoint(tmp_path / "a.pt", tiny_train_cfg, seed=0)
    openings = "".join(f'[SetUp "1"]\n[FEN "{fen}"]\n\n*\n\n' for fen in (ROOK_UP_OPENING, QUEEN_UP_OPENING))
    (tmp_path / "openings.pgn").write_text(openings, encoding="utf-8")

    main(["--checkpoint", str(engine), "--device", "cpu", "match", "--stockfish", str(_stand_in_stockfish(tmp_path)), "--elo", "1500",
          "--games", "4", "--openings", str(tmp_path / "openings.pgn"), "--pgn", str(tmp_path / "games.pgn"), *extra])
    [level] = json.loads(capsys.readouterr().out)["levels"]
    assert (level["wins"], level["draws"], level["losses"], level["elo_estimate"]) == (0, 4, 0, 1500)
    assert level["draws_by"] == {"stalemate": 0, "insufficient_material": 0, "threefold_repetition": 0, "fifty_moves": 4, "max_plies": 0}
    evaluations = sorted((e["fen"], e["engine_white"], e["termination"], e["depth"], e["cp"], e["mate"]) for e in level["draw_evals"])
    assert evaluations == [(ROOK_UP_DRAWN, False, "fifty_moves", depth, -400, None), (ROOK_UP_DRAWN, True, "fifty_moves", depth, 400, None),
                           (QUEEN_UP_DRAWN, False, "fifty_moves", depth, None, -5), (QUEEN_UP_DRAWN, True, "fifty_moves", depth, None, 5)]
    converted = level["won_draws_as_wins"]
    assert level["won_draws"] == won
    assert (converted["wins"], converted["draws"], converted["losses"], converted["elo_estimate"]) == (won, 4 - won, 0, estimate)

    with open(tmp_path / "games.pgn", encoding="utf-8") as f:
        games = list(iter(lambda: chess.pgn.read_game(f), None))
    assert [(g.headers["Result"], g.headers["Termination"]) for g in games] == [("1/2-1/2", "fifty_moves")] * 4
    assert sorted((g.board().fen(), g.end().board().fen()) for g in games) == [(ROOK_UP_OPENING, ROOK_UP_DRAWN)] * 2 + [(QUEEN_UP_OPENING, QUEEN_UP_DRAWN)] * 2


@pytest.mark.parametrize("extra, message", [
    (["--games", "3"], "--games must be a positive even number, received: 3"),
    (["--games", "0"], "--games must be a positive even number, received: 0"),
    (["--elo", "1500"], "--elo goes with --stockfish and only with it, received: --elo [1500]"),
    (["--max-plies", "0"], "--max-plies must be > 0, received: 0"),
    (["--eval-depth", "0"], "--eval-depth must be > 0, received: 0"),
    (["--won-cp", "0"], "--won-cp must be > 0, received: 0"),
])
def test_match_cli_rejects_invalid_arguments(extra: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--checkpoint", "unused.pt", "match", "--opponent", "unused.pt", "--openings", "unused.pgn", *extra])
    assert message in capsys.readouterr().err
