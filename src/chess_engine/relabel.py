import chess
import numpy as np

from collections.abc import Sequence
from typing import NamedTuple
from chess_engine.search import terminal_value
from data.board import BOARD_TOKENS, encode_fen


_PIECES = "PNBRQKpnbrqk"
_CASTLING = ((1, "K"), (2, "Q"), (4, "k"), (8, "q"))


class NextPositions(NamedTuple):
    """The positions after every legal move of a batch of positions, one row per move, positions in python-chess order"""

    boards: np.ndarray
    origins: np.ndarray
    decided: np.ndarray


class Lookahead(NamedTuple):
    """The depth-1 lookahead of a batch of positions for the side to move"""

    values: np.ndarray
    outcomes: np.ndarray
    best: np.ndarray


def decode_tokens(tokens: Sequence[int]) -> chess.Board:
    """Returns the position of a row of board tokens with white to move (the way encode_fen writes it)."""

    if len(tokens) != BOARD_TOKENS:
        raise ValueError(f"tokens must hold {BOARD_TOKENS} ids, received: {len(tokens)}")
    *squares, castling, en_passant, halfmove = (int(token) for token in tokens)
    if not all(0 <= piece <= 12 for piece in squares) or not 13 <= castling <= 28 or not 29 <= en_passant <= 37 or not 38 <= halfmove <= 138:
        raise ValueError(f"tokens must be squares 0-12, castling 13-28, en passant 29-37, halfmove clock 38-138, received: {list(tokens)}")

    board = chess.Board.empty()
    for square, piece in enumerate(squares):
        if piece:
            board.set_piece_at(square, chess.Piece.from_symbol(_PIECES[piece - 1]))
    board.set_castling_fen("".join(letter for bit, letter in _CASTLING if (castling - 13) & bit) or "-")
    board.ep_square = None if en_passant == 29 else chess.square(en_passant - 30, 5)
    board.halfmove_clock = halfmove - 38
    if not board.is_valid():
        raise ValueError(f"tokens must encode a legal position, received: {board.fen(en_passant='fen')}")

    return board


def next_positions(boards: np.ndarray) -> NextPositions:
    """
    Returns every legal move of (n, 67) board token rows: the position after it (m, 67), the row it was played from (m,),
    and its value by the rules for the side that played it (m,) (NaN means that play goes on).
    """

    next_boards: list[list[int]] = []
    origins: list[int] = []
    decided: list[float] = []
    for i, row in enumerate(boards):
        board = decode_tokens(row.tolist())
        if not any(board.legal_moves):
            raise ValueError(f"boards must have a legal move, received: {board.fen()}")
        for move in list(board.legal_moves):
            board.push(move)
            value = terminal_value(board)
            next_boards.append(encode_fen(board.fen(en_passant="legal")))
            origins.append(i)
            decided.append(float("nan") if value is None else value)
            board.pop()

    return NextPositions(np.array(next_boards, dtype=np.uint8).reshape(-1, BOARD_TOKENS), np.array(origins, dtype=np.int64), np.array(decided, dtype=np.float64))


def best_moves(positions: NextPositions, values: np.ndarray, outcomes: np.ndarray) -> Lookahead:
    """
    Returns the lookahead of the original positions: the value and the loss/draw/win probabilities of each one's best move, and that move's row.

    Note: values and outcomes are only for positions where play goes on, for the side to move (the opponent).
    Note: the best move is the first of the highest valued ones (like choose_move).
    """

    open_ = np.isnan(positions.decided)
    move_values = positions.decided.copy()
    move_values[open_] = 1.0 - values.astype(np.float64)
    move_outcomes = np.zeros((len(move_values), 3), dtype=np.float32)
    move_outcomes[positions.decided == 0.5, 1] = 1.0
    move_outcomes[positions.decided == 1.0, 2] = 1.0
    move_outcomes[open_] = outcomes[:, ::-1]

    starts = np.unique(positions.origins, return_index=True)[1]
    best = np.array([start + np.argmax(moves) for start, moves in zip(starts, np.split(move_values, starts[1:]))])

    return Lookahead(move_values[best], move_outcomes[best], best)
