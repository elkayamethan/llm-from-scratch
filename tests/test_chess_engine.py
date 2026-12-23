import io
import sys
from collections.abc import Sequence
from pathlib import Path

import chess
import pytest
import torch
from torch.optim import AdamW

from architecture.models import GPT, ChessNet
from chess_engine import ValueNetEvaluator, choose_move, load_value_net, run_uci, score_moves, terminal_value, termination
from cli.chess_uci import main
from common.checkpoint import save_checkpoint
from common.config.schemas import ChessConfig, GPTConfig, RunConfig, TrainingConfig
from data.board import bin_centers, encode_fen

BACK_RANK_MATE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"


def _constant(value: float):
    def evaluate(fens: Sequence[str]) -> list[float]:
        return [value] * len(fens)
    return evaluate


def _allows_mate_in_one(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    try:
        for reply in list(board.legal_moves):
            board.push(reply)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return True
        return False
    finally:
        board.pop()


def test_terminal_value_follows_the_rules() -> None:
    assert terminal_value(chess.Board("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 1 1")) == 1.0
    assert terminal_value(chess.Board("k7/2Q5/1K6/8/8/8/8/8 b - - 1 1")) == 0.5
    assert terminal_value(chess.Board("k7/8/1K6/8/8/8/8/8 b - - 0 1")) == 0.5
    assert terminal_value(chess.Board("k7/8/1K6/8/8/8/8/7Q b - - 100 80")) == 0.5
    assert terminal_value(chess.Board("k7/8/1K6/8/8/8/8/7Q b - - 99 80")) is None


@pytest.mark.parametrize("fen, rule", [
    ("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 100 80", "checkmate"),
    ("k7/2Q5/1K6/8/8/8/8/8 b - - 1 1", "stalemate"),
    ("k7/8/1K6/8/8/8/8/8 b - - 0 1", "insufficient_material"),
    ("k7/8/1K6/8/8/8/8/7Q b - - 100 80", "fifty_moves"),
    ("k7/8/1K6/8/8/8/8/7Q b - - 99 80", None),
])
def test_termination_names_the_rule_that_ends_the_game(fen: str, rule: str | None) -> None:
    """A mate on the 100th halfmove is a mate, not a fifty-move draw."""
    assert termination(chess.Board(fen)) == rule


def test_termination_names_a_repetition_at_its_third_occurrence() -> None:
    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(uci)
    assert termination(board) is None
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(uci)
    assert termination(board) == "threefold_repetition"


def test_mate_in_one_is_played_without_the_evaluator() -> None:
    assert choose_move(chess.Board(BACK_RANK_MATE), _constant(0.5)).uci() == "a1a8"


def test_stalemate_scores_as_a_draw_and_is_avoided_when_winning() -> None:
    board = chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")
    values = {m.uci(): v for m, v in score_moves(board, _constant(0.0))}
    assert values["c1c7"] == 0.5 and values["c1c8"] == 1.0
    assert choose_move(board, _constant(0.0)).uci() != "c1c7"


def test_threefold_repetition_scores_as_a_draw() -> None:
    board = chess.Board("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1")
    for uci in ["d1d2", "a8b8", "d2d1", "b8a8", "d1d2", "a8b8", "d2d1", "b8a8"]:
        board.push_uci(uci)
    values = {m.uci(): v for m, v in score_moves(board, _constant(0.0))}
    assert values["d1d2"] == 0.5 and values["d1d3"] == 1.0
    assert choose_move(board, _constant(0.0)).uci() != "d1d2"


def test_only_a_third_occurrence_is_a_draw() -> None:
    board = chess.Board("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1")
    for uci in ["d1d2", "a8b8", "d2d1", "b8a8", "d1d2", "a8b8"]:
        board.push_uci(uci)
    values = {m.uci(): v for m, v in score_moves(board, _constant(0.0))}
    assert values["d2d1"] == 1.0


def test_depth_2_stops_at_a_draw_by_the_rules() -> None:
    board = chess.Board("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1")
    for uci in ["d1d2", "a8b8", "d2d1", "b8a8", "d1d2", "a8b8", "d2d1", "b8a8"]:
        board.push_uci(uci)
    assert dict(score_moves(board, _constant(0.0), depth=2))[chess.Move.from_uci("d1d2")] == 0.5


def test_child_scores_are_flipped_to_the_side_that_moved() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board_after_d5 = board.copy()
    board_after_d5.push_uci("d7d5")
    target = board_after_d5.fen()

    def evaluate(fens: Sequence[str]) -> list[float]:
        return [0.2 if fen == target else 0.8 for fen in fens]

    assert choose_move(board, evaluate).uci() == "d7d5"


def test_evaluator_receives_fens_with_legal_only_en_passant() -> None:
    seen: list[str] = []

    def record(fens: Sequence[str]) -> list[float]:
        seen.extend(fens)
        return [0.5] * len(fens)

    choose_move(chess.Board(), record)
    assert "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" in seen
    seen.clear()
    choose_move(chess.Board("rnbqkbnr/pppppppp/8/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2"), record)
    assert "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3" in seen


def test_depth_2_scores_a_move_by_the_best_reply() -> None:
    board = chess.Board("4r1k1/5ppp/8/8/R7/8/5PPP/6K1 w - - 0 1")
    values = dict(score_moves(board, _constant(0.9), depth=2))
    assert any(_allows_mate_in_one(board, m) for m in values)
    for move, value in values.items():
        assert value == (0.0 if _allows_mate_in_one(board, move) else 0.9), move.uci()
    assert not _allows_mate_in_one(board, choose_move(board, _constant(0.5), depth=2))
    assert board.fen() == "4r1k1/5ppp/8/8/R7/8/5PPP/6K1 w - - 0 1"


def test_evaluator_is_called_once_per_move_choice() -> None:
    calls: list[int] = []

    def count(fens: Sequence[str]) -> list[float]:
        calls.append(len(fens))
        return [0.5] * len(fens)

    choose_move(chess.Board(), count, depth=1)
    choose_move(chess.Board(), count, depth=2)
    assert calls == [20, 400]
    with pytest.raises(ValueError, match="depth must be 1 or 2"):
        choose_move(chess.Board(), count, depth=3)


def _chess_cfg() -> ChessConfig:
    return ChessConfig(architecture="chess", context_length=67, embedding_dim=32, n_heads=4, n_transformer_layers=2,
                       ffn_dim=64, vocab_size=139, value_bins=15, attention_impl="manual")


def test_value_net_evaluator_is_the_expected_win_probability() -> None:
    torch.manual_seed(0)
    model = ChessNet(_chess_cfg())
    fens = [chess.STARTING_FEN, BACK_RANK_MATE]
    assert ValueNetEvaluator(model)(fens) == pytest.approx([0.5, 0.5])
    with torch.no_grad():
        model.value_head.weight.normal_()
    idx = torch.tensor([encode_fen(fen) for fen in fens])
    expected = torch.softmax(model(idx)[:, 0], dim=-1) @ bin_centers(15)
    assert ValueNetEvaluator(model)(fens) == pytest.approx(expected.tolist(), abs=1e-6)
    assert torch.allclose(ValueNetEvaluator(model).values(idx), expected, atol=1e-6)


def test_value_net_evaluator_takes_a_choice_the_rules_decide_alone() -> None:
    board = chess.Board("k7/N1K5/8/8/8/8/8/8 b - - 0 1")
    assert score_moves(board, ValueNetEvaluator(ChessNet(_chess_cfg()))) == [(chess.Move.from_uci("a8a7"), 0.5)]


def test_load_value_net_round_trips_a_chess_checkpoint(tmp_path: Path, tiny_model_cfg: GPTConfig, tiny_train_cfg: TrainingConfig) -> None:
    torch.manual_seed(0)
    model = ChessNet(_chess_cfg())
    run_cfg = RunConfig(run_name="c", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=_chess_cfg(), training=tiny_train_cfg)
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=AdamW(model.parameters()), global_step=0, epoch=0, run_cfg=run_cfg)
    loaded = load_value_net(tmp_path / "c.pt", device=torch.device("cpu"))
    assert not loaded.training
    for (name, a), (_, b) in zip(model.named_parameters(), loaded.named_parameters()):
        assert torch.equal(a, b), name

    gpt = GPT(tiny_model_cfg)
    gpt_run_cfg = run_cfg.model_copy(update={"model": tiny_model_cfg})
    save_checkpoint(tmp_path / "g.pt", model=gpt, optimizer=AdamW(gpt.parameters()), global_step=0, epoch=0, run_cfg=gpt_run_cfg)
    with pytest.raises(ValueError, match="checkpoint must hold a chess model, received: GPTConfig"):
        load_value_net(tmp_path / "g.pt", device=torch.device("cpu"))


def test_uci_session() -> None:
    commands = io.StringIO("uci\nisready\nposition fen " + BACK_RANK_MATE + "\ngo wtime 1000 btime 1000\n"
                           "setoption name Depth value 2\nposition startpos moves e2e4 e7e5\ngo\nfrobnicate\nquit\nisready\n")
    out = io.StringIO()
    run_uci(_constant(0.5), commands.readline, out)
    lines = out.getvalue().splitlines()
    assert lines[:4] == ["id name llm-from-scratch chess", "id author Ethan Elkayam", "option name Depth type spin default 1 min 1 max 2", "uciok"]
    assert lines[4:6] == ["readyok", "bestmove a1a8"]
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert len(lines) == 7 and chess.Move.from_uci(lines[6].split()[1]) in board.legal_moves


class _Flushes(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flushed = 0

    def flush(self) -> None:
        super().flush()
        self.flushed = len(self.getvalue())


def test_uci_flushes_every_reply_and_stops_at_end_of_input() -> None:
    out = _Flushes()
    commands = iter(["uci\n", "\n", "isready\n", "go\n", ""])

    def read() -> str:
        assert out.flushed == len(out.getvalue()), "a reply was not flushed before the next read"
        line = next(commands, None)
        assert line is not None, "read again after the end of input"
        return line

    run_uci(_constant(0.5), read, out)
    lines = out.getvalue().splitlines()
    assert lines[-2] == "readyok" and chess.Move.from_uci(lines[-1].split()[1]) in chess.Board().legal_moves


def test_uci_applies_moves_the_depth_option_and_new_games() -> None:
    defended = "4r1k1/5ppp/8/8/R7/8/5PPP/6K1 w - - 0 1"
    blunder = chess.Board(defended)
    blunder.push_uci("a4a7")

    def evaluate(fens: Sequence[str]) -> list[float]:
        return [0.0 if fen == blunder.fen() else 0.5 for fen in fens]

    commands = io.StringIO(f"position fen {BACK_RANK_MATE} moves a1b1 g8h8\ngo\nposition fen {defended}\ngo\n"
                           "setoption name Depth value 2\ngo\nucinewgame\ngo\n")
    out = io.StringIO()
    run_uci(evaluate, commands.readline, out)
    moves = [chess.Move.from_uci(line.split()[1]) for line in out.getvalue().splitlines()]
    assert [m.uci() for m in moves[:2]] == ["b1b8", "a4a7"] and _allows_mate_in_one(chess.Board(defended), moves[1])
    assert not _allows_mate_in_one(chess.Board(defended), moves[2])
    assert moves[3] in chess.Board().legal_moves


def test_chess_uci_plays_a_checkpoint_over_stdin_and_stdout(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    model = ChessNet(_chess_cfg())
    run_cfg = RunConfig(run_name="c", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=_chess_cfg(), training=tiny_train_cfg)
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=AdamW(model.parameters()), global_step=0, epoch=0, run_cfg=run_cfg)
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"uci\nposition fen {BACK_RANK_MATE}\ngo\nquit\n"))
    main(["--checkpoint", str(tmp_path / "c.pt"), "--device", "cpu", "--depth", "2"])
    lines = capsys.readouterr().out.splitlines()
    assert "option name Depth type spin default 2 min 1 max 2" in lines and lines[-1] == "bestmove a1a8"
