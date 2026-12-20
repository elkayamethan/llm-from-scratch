import chess

from collections.abc import Callable
from typing import TextIO
from chess_engine.evaluator import Evaluator
from chess_engine.search import choose_move


def _position(tokens: list[str]) -> chess.Board:
    """Returns the board from a UCI command - either from startpos or fen, then optional moves"""

    if tokens[:1] == ["startpos"]:
        board, rest = chess.Board(), tokens[1:]
    elif tokens[:1] == ["fen"] and len(tokens) >= 7:
        board, rest = chess.Board(" ".join(tokens[1:7])), tokens[7:]
    else:
        raise ValueError(f"position must be 'startpos' or 'fen' with 6 fields, received: {' '.join(tokens)}")

    if rest and rest[0] != "moves":
        raise ValueError(f"position must be 'startpos' or 'fen' with 6 fields, received: {' '.join(tokens)}")
    for move in rest[1:]:
        board.push_uci(move)

    return board


def run_uci(evaluator: Evaluator, read: Callable[[], str], write: TextIO, *, depth: int = 1, name: str = "llm-from-scratch chess") -> None:
    """
    Runs a UCI session: reads one command per call to read until 'quit' or the end of input (""), and writes the replies to write.

    Note: every reply is flushed before the next read.
    """

    def reply(*lines: str) -> None:
        for line in lines:
            write.write(line + "\n")
        write.flush()

    board = chess.Board()
    while (line := read()) != "":
        tokens = line.split()
        if not tokens:
            continue
        command, args = tokens[0], tokens[1:]

        if command == "quit":
            return
        if command == "uci":
            reply(f"id name {name}", "id author Ethan Elkayam", f"option name Depth type spin default {depth} min 1 max 2", "uciok")
        elif command == "isready":
            reply("readyok")
        elif command == "setoption" and len(args) == 4 and args[0] == "name" and args[1].lower() == "depth" and args[2] == "value":
            if args[3] not in ("1", "2"):
                raise ValueError(f"Depth must be 1 or 2, received: {args[3]}")
            depth = int(args[3])
        elif command == "ucinewgame":
            board = chess.Board()
        elif command == "position":
            board = _position(args)
        elif command == "go":
            reply(f"bestmove {choose_move(board, evaluator, depth=depth).uci()}")
