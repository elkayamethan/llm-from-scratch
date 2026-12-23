import math
import chess

from collections.abc import Sequence
from typing import NamedTuple
from chess_engine.search import Mover, terminal_value, termination


class GameRecord(NamedTuple):
    """One finished game of a match."""

    board: chess.Board
    engine_white: bool
    result: str
    termination: str


def play_game(white: Mover, black: Mover, board: chess.Board, *, max_plies: int = 400) -> str:
    """
    Plays from board until the game ends by the rules, returns: '1-0', '0-1' or '1/2-1/2'.

    Note: a game still running after max_plies more plies is scored as a draw.
    Note: board is played on in place.
    """

    for _ in range(max_plies):
        if terminal_value(board) is not None:
            break
        mover = white if board.turn == chess.WHITE else black
        board.push(mover(board))

    if board.is_checkmate():
        return "0-1" if board.turn == chess.WHITE else "1-0"

    return "1/2-1/2"


def play_match(engine: Mover, opponent: Mover, openings: Sequence[chess.Board], *, max_plies: int = 400) -> list[GameRecord]:
    """Returns the games of the match, two per opening (white then black)"""

    games = []
    for opening in openings:
        for engine_white in (True, False):
            white, black = (engine, opponent) if engine_white else (opponent, engine)
            board = opening.copy()
            result = play_game(white, black, board, max_plies=max_plies)
            games.append(GameRecord(board, engine_white, result, termination(board) or "max_plies"))

    return games


def _elo(score: float) -> float:
    """Returns the Elo difference at which the Elo model expects 'score'."""

    return -400 * math.log10(1 / score - 1)


def elo_difference(wins: int, draws: int, losses: int) -> tuple[float, float]:
    """Returns (Elo difference implied by the score, half-width of its 95% interval) under the Elo model."""

    games = wins + draws + losses
    if games <= 0:
        raise ValueError(f"games must be > 0, received: {games}")
    score = (wins + draws / 2) / games
    if not 0 < score < 1:
        raise ValueError(f"score must be strictly between 0 and 1, received: {score} from {wins}/{draws}/{losses}")

    variance = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score**2) / games
    half = 1.96 * math.sqrt(variance / games)
    low, high = (min(max(s, 1e-6), 1 - 1e-6) for s in (score - half, score + half))

    return _elo(score), (_elo(high) - _elo(low)) / 2
