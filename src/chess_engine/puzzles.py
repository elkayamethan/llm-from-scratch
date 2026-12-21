import io
import chess
import chess.pgn
import numpy as np

from collections.abc import Sequence
from chess_engine.search import Mover
from data.board import BOARD_TOKENS, encode_fen


_MATCHED_TOKENS = BOARD_TOKENS - 1


def puzzle_board(pgn: str, moves: Sequence[str]) -> chess.Board:
    """Returns the position the puzzle's solver should face (loads pgn and pushes opponent's blunder)"""

    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        raise ValueError(f"pgn must hold a game, received: {pgn[:80]!r}")

    board = game.end().board()
    board.push_uci(moves[0])

    return board


def solves_puzzle(pgn: str, moves: Sequence[str], choose: Mover) -> bool:
    """
    Returns whether 'choose' finds every correct move of a Lichess puzzle.

    Note: a move that differs from the solution still counts if it mates.
    """

    board = puzzle_board(pgn, moves)
    for i in range(1, len(moves)):
        if i % 2 == 1:
            predicted = choose(board)
            if predicted.uci() != moves[i]:
                board.push(predicted)
                return board.is_checkmate()
        board.push_uci(moves[i])

    return True


def positions_in(boards: np.ndarray, fens: Sequence[str], *, chunk_size: int = 1 << 22) -> np.ndarray:
    """
    Returns, for each FEN, whether its position appears among boards (rows of BOARD_TOKENS tokens, e.g. a mapped train_boards.bin).

    Note: positions match exactly on their first BOARD_TOKENS - 1 tokens (all tokens but the halfmove clock).
    Note: boards is read chunk_size rows at a time, so a memory-mapped file is never loaded whole.
    """

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, received: {chunk_size}")

    keys = [bytes(encode_fen(fen)[:_MATCHED_TOKENS]) for fen in fens]
    wanted, seen = set(keys), set()
    for start in range(0, len(boards), chunk_size):
        chunk = np.ascontiguousarray(boards[start : start + chunk_size, :_MATCHED_TOKENS])
        seen |= wanted.intersection(map(bytes, chunk))

    return np.array([key in seen for key in keys], dtype=bool)
