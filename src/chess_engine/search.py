import chess

from collections.abc import Callable
from chess_engine.evaluator import Evaluator


Mover = Callable[[chess.Board], chess.Move]


def termination(board: chess.Board) -> str | None:
    """Returns the rule that ends the game on board ('checkmate', 'stalemate', 'insufficient_material', 'threefold_repetition', 'fifty_moves'), otherwise None."""

    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_repetition(3):
        return "threefold_repetition"
    if board.halfmove_clock >= 100:
        return "fifty_moves"
    return None


def terminal_value(board: chess.Board) -> float | None:
    """Returns the value of the board for the side that just moved when the game is over, otherwise None."""

    rule = termination(board)
    if rule is None:
        return None
    return 1.0 if rule == "checkmate" else 0.5


def score_moves(board: chess.Board, evaluator: Evaluator, *, depth: int = 1) -> list[tuple[chess.Move, float]]:
    """
    Returns every legal move with its value, from the side to move.
    In depth 1: the value is for the position that move leads into.
    In depth 2: the value is for the position that the opponents best reply leads into.

    Note: positions where the game is over are scored by the rules.
    Note: the board is restored before returning.
    """

    moves = list(board.legal_moves)
    if depth != 1 and depth != 2:
        raise ValueError(f"depth must be 1 or 2, received: {depth}")
    if len(moves) == 0:
        raise ValueError(f"board must have a legal move, received: {board.fen()}")

    results = []
    scores = {}
    to_evaluate = []
    for move_1 in board.legal_moves:
        board.push(move_1)
        term_val = terminal_value(board)
        if term_val is not None:
            results.append((move_1, term_val))
        else:
            scores[move_1] = []
            if depth == 1:
                to_evaluate.append((move_1, board.fen(en_passant="legal")))
            else:
                for move_2 in board.legal_moves:
                    board.push(move_2)
                    term_val = terminal_value(board)
                    if term_val is not None:
                        scores[move_1].append(1 - term_val)
                    else:
                        to_evaluate.append((move_1, board.fen(en_passant="legal")))
                    board.pop()
        board.pop()

    scores_lst = evaluator([fen for _, fen in to_evaluate])
    for score, (move, _) in zip(scores_lst, to_evaluate, strict=True):
        scores[move].append(score if depth == 2 else 1 - score)
    for move, scores in scores.items():
        results.append((move, min(scores)))

    return sorted(results, key=lambda x: moves.index(x[0]))


def choose_move(board: chess.Board, evaluator: Evaluator, *, depth: int = 1) -> chess.Move:
    """Returns the highest valued move (from `score_moves`), tiebreak is python-chess order."""

    return max(score_moves(board, evaluator, depth=depth), key=lambda x: x[1])[0]
