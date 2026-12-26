import chess
import numpy as np
import pytest
import torch

from chess_engine import ValueNetEvaluator, best_moves, choose_move, decode_tokens, next_positions, score_moves
from data.board import bin_centers, encode_fen
from _chess_helpers import FIFTY_MOVES, SPECIAL, board_rows, chess_fens, chess_model  # pyright: ignore[reportMissingImports]


def _key(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:5])


def test_decode_tokens_returns_the_side_to_moves_view() -> None:
    for fen in chess_fens(4, 60):
        board = chess.Board(fen)
        seen = board if board.turn == chess.WHITE else board.mirror()
        decoded = decode_tokens(encode_fen(fen))
        assert decoded.turn == chess.WHITE and _key(decoded) == _key(seen), fen
    assert decode_tokens(encode_fen("8/8/8/8/8/8/8/K1k5 w - - 150 99")).halfmove_clock == 100


@pytest.mark.parametrize("tokens, message", [
    ([0] * 66, "tokens must hold 67 ids, received: 66"),
    ([13] + [0] * 63 + [13, 29, 38], "tokens must be squares 0-12"),
    ([0] * 64 + [13, 29, 38], "tokens must encode a legal position"),
])
def test_decode_tokens_rejects_rows_no_position_has(tokens: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        decode_tokens(tokens)


def test_predict_reads_the_value_from_all_bins_and_the_outcomes_from_three() -> None:
    model, x = chess_model(), torch.from_numpy(board_rows(chess_fens(1, 10))).long()
    values, outcomes = ValueNetEvaluator(model).predict(x)
    p = torch.softmax(model(x)[:, 0], dim=-1)
    assert torch.allclose(values, p @ bin_centers(15)) and torch.equal(values, ValueNetEvaluator(model).values(x))
    assert outcomes.shape == (len(x), 3) and torch.allclose(outcomes.sum(-1), torch.ones(len(x)))
    assert torch.allclose(outcomes[:, 2] / outcomes[:, 0], p[:, 14] / p[:, 0]) and torch.allclose(outcomes[:, 1] / outcomes[:, 0], p[:, 7] / p[:, 0])


def test_the_lookahead_is_the_engines_move_its_value_and_the_next_positions_outcomes_reversed() -> None:
    evaluator, rows = ValueNetEvaluator(chess_model()), board_rows(chess_fens(3, 50))
    positions = next_positions(rows)
    open_ = np.isnan(positions.decided)
    values, outcomes = (t.numpy() for t in evaluator.predict(torch.from_numpy(positions.boards[open_]).long()))
    look = best_moves(positions, values, outcomes)
    for i, row in enumerate(rows):
        board = decode_tokens(row.tolist())
        move = choose_move(board, evaluator)
        board.push(move)
        assert positions.origins[look.best[i]] == i and positions.boards[look.best[i]].tolist() == encode_fen(board.fen(en_passant="legal"))
        board.pop()
        assert look.values[i] == pytest.approx(max(value for _, value in score_moves(board, evaluator)), abs=1e-6)
        if not np.isnan(positions.decided[look.best[i]]):
            continue
        after = evaluator.predict(torch.from_numpy(positions.boards[look.best[i]][None]).long())[1][0]
        assert np.allclose(look.outcomes[i], after.numpy()[::-1], atol=1e-6)


def test_moves_that_end_the_game_are_labeled_by_the_rules() -> None:
    positions = next_positions(board_rows([SPECIAL[3], FIFTY_MOVES]))
    count = int(np.isnan(positions.decided).sum())
    look = best_moves(positions, np.full(count, 0.5), np.full((count, 3), 1 / 3))
    assert look.values.tolist() == [1.0, 0.5] and look.outcomes.tolist() == [[0, 0, 1], [0, 1, 0]]
    assert (positions.decided[positions.origins == 1] == 0.5).all()


def test_next_positions_rejects_a_position_without_moves() -> None:
    with pytest.raises(ValueError, match="legal move"):
        next_positions(board_rows([chess.STARTING_FEN, "k7/8/1K6/8/8/8/8/3Q4 w - - 0 1", "R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"]))


def test_equal_moves_go_to_the_first_one() -> None:
    positions = next_positions(board_rows([chess.STARTING_FEN, SPECIAL[0]]))
    n = len(positions.origins)
    assert best_moves(positions, np.full(n, 0.25), np.full((n, 3), 1 / 3)).best.tolist() == [0, 20]
