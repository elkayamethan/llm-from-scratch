import argparse
import csv
import json
import random
import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from functools import partial
from itertools import islice
from pathlib import Path
from chess_engine import GameRecord, Mover, ValueNetEvaluator, choose_move, elo_difference, load_value_net, play_match, positions_in, puzzle_board, solves_puzzle
from common.device import resolve_device
from data.board import BOARD_TOKENS, load_board_meta

_DRAW_RULES = ("stalemate", "insufficient_material", "threefold_repetition", "fifty_moves", "max_plies")
_EVALUATED_DRAWS = ("threefold_repetition", "fifty_moves", "max_plies")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a chess value network on either puzzles or matches, prints JSON report.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a chess checkpoint written by 'train'")
    parser.add_argument("--device", default=None, help="default is the available accelerator")
    parser.add_argument("--depth", type=int, choices=[1, 2], default=1, help="plies searched")
    modes = parser.add_subparsers(dest="mode", required=True)

    puzzles = modes.add_parser("puzzles", help="DeepMind's puzzle protocol")
    puzzles.add_argument("--puzzles", type=Path, required=True, help="DeepMind's puzzles.csv")
    puzzles.add_argument("--limit", type=int, default=None, help="Only the first N puzzles")
    puzzles.add_argument("--data-dir", type=Path, default=None, help="board-value data whose train split is checked for the puzzle positions")

    match = modes.add_parser("match", help="games from an opening book against either Stockfish or another checkpoint")
    opponents = match.add_mutually_exclusive_group(required=True)
    opponents.add_argument("--stockfish", type=Path, help="a Stockfish binary")
    opponents.add_argument("--opponent", type=Path, help="another chess checkpoint")
    match.add_argument("--elo", type=int, nargs="+", default=None, help="Stockfish UCI_Elo levels")
    match.add_argument("--opponent-depth", type=int, choices=[1, 2], default=None, help="default is --depth")
    match.add_argument("--games", type=int, default=100, help="games per opponent or stockfish level, two per opening")
    match.add_argument("--movetime", type=float, default=0.1, help="Stockfish seconds per move")
    match.add_argument("--openings", type=Path, required=True, help="a PGN of openings")
    match.add_argument("--seed", type=int, default=0, help="seed of the opening sample")
    match.add_argument("--max-plies", type=int, default=400, help="plies after which a game is a draw")
    match.add_argument("--eval-depth", type=int, default=20, help="depth at which a full-strength Stockfish evaluates drawn final positions")
    match.add_argument("--won-cp", type=int, default=400, help="centipawns for the engine from which a drawn final position counts as won")
    match.add_argument("--pgn", type=Path, default=None, help="a PGN file to write every game to")

    args = parser.parse_args(argv)
    if args.mode == "puzzles":
        if args.limit is not None and args.limit <= 0:
            parser.error(f"--limit must be > 0, received: {args.limit}")
    else:
        if (args.stockfish is None) != (args.elo is None):
            parser.error(f"--elo goes with --stockfish and only with it, received: --elo {args.elo}")
        if args.games <= 0 or args.games % 2 != 0:
            parser.error(f"--games must be a positive even number, received: {args.games}")
        if args.movetime <= 0:
            parser.error(f"--movetime must be > 0, received: {args.movetime}")
        if args.max_plies <= 0:
            parser.error(f"--max-plies must be > 0, received: {args.max_plies}")
        if args.eval_depth <= 0:
            parser.error(f"--eval-depth must be > 0, received: {args.eval_depth}")
        if args.won_cp <= 0:
            parser.error(f"--won-cp must be > 0, received: {args.won_cp}")

    return args


def _puzzles(args: argparse.Namespace, choose: Mover) -> dict:
    """Returns the puzzle report: accuracy overall and per 500-point rating band, plus the overlap with a train split (if given)."""

    with open(args.puzzles, newline="", encoding="utf-8") as f:
        rows = list(islice(csv.DictReader(f), args.limit))
    if not rows:
        raise ValueError(f"puzzles must hold at least one puzzle, received: {args.puzzles}")

    solved = [solves_puzzle(row["PGN"], row["Moves"].split(), choose) for row in rows]
    bands: dict[int, list[bool]] = {}
    for row, ok in zip(rows, solved):
        bands.setdefault(int(row["Rating"]) // 500 * 500, []).append(ok)
    report: dict = {
        "puzzles": len(rows),
        "accuracy": sum(solved) / len(rows),
        "by_rating": {f"{low}-{low + 499}": sum(oks) / len(oks) for low, oks in sorted(bands.items())},
    }

    if args.data_dir is not None:
        load_board_meta(args.data_dir)
        boards = np.memmap(args.data_dir / "train_boards.bin", dtype=np.uint8, mode="r").reshape(-1, BOARD_TOKENS)
        seen = positions_in(boards, [puzzle_board(row["PGN"], row["Moves"].split()).fen() for row in rows])
        unseen = [ok for ok, was_seen in zip(solved, seen) if not was_seen]
        report |= {"seen_in_training": float(seen.mean()), "accuracy_unseen": sum(unseen) / len(unseen) if unseen else None}

    return report


def _score(wins: int, draws: int, losses: int, level: int | None = None) -> dict:
    """Returns the wins, draws and losses with the Elo difference (only when the score allows one), and the estimate if a level is given."""

    report: dict = {"wins": wins, "draws": draws, "losses": losses}
    if 0 < wins + draws / 2 < wins + draws + losses:
        difference, margin = elo_difference(wins, draws, losses)
        report |= {"elo_difference": round(difference), "margin_95": round(margin)}
        if level is not None:
            report["elo_estimate"] = level + report["elo_difference"]

    return report


def _result(games: list[GameRecord], level: int | None = None) -> dict:
    """Returns the engine's score over games, where draws are counted by the rule that ended them."""

    wins = sum(g.result != "1/2-1/2" and (g.result == "1-0") == g.engine_white for g in games)
    draws = sum(g.result == "1/2-1/2" for g in games)
    draws_by = {rule: sum(g.termination == rule for g in games) for rule in _DRAW_RULES}

    return _score(wins, draws, len(games) - wins - draws, level) | {"draws_by": draws_by}


def _draw_eval(analyst: chess.engine.SimpleEngine, game: GameRecord, depth: int) -> dict:
    """Returns a full-strength Stockfish's evaluation of a drawn game's final position."""

    probe = game.board.copy(stack=False)
    probe.halfmove_clock = 0
    info = analyst.analyse(probe, chess.engine.Limit(depth=depth), game=object(), info=chess.engine.INFO_SCORE)
    score = info.get("score")
    if score is None:
        raise ValueError(f"Stockfish must report a score, received: {info} for {probe.fen()}")
    side = score.pov(chess.WHITE if game.engine_white else chess.BLACK)

    return {"termination": game.termination, "engine_white": game.engine_white, "fen": game.board.fen(), "depth": info.get("depth"),
            "cp": side.score(), "mate": side.mate()}


def _won(evaluation: dict, won_cp: int) -> bool:
    """Returns whether an evaluation from `_draw_eval` is won for the engine: a mate for it, or at least won_cp centipawns."""

    mate, cp = evaluation["mate"], evaluation["cp"]
    return (mate is not None and mate > 0) or (cp is not None and cp >= won_cp)


def _write_pgn(path: Path, matches: list[tuple[list[GameRecord], str, str]]) -> None:
    """Writes the games of every (games, engine name, opponent name) match to a PGN file, with the result and the rule that ended each."""

    with open(path, "w", encoding="utf-8") as f:
        for games, engine, opponent in matches:
            for game in games:
                pgn = chess.pgn.Game.from_board(game.board)
                pgn.headers["White"], pgn.headers["Black"] = (engine, opponent) if game.engine_white else (opponent, engine)
                pgn.headers["Result"] = game.result
                pgn.headers["Termination"] = game.termination
                print(pgn, file=f, end="\n\n")


def _openings(path: Path, games: int, seed: int) -> list[chess.Board]:
    """Returns games // 2 positions, sampled from the ends of the PGN's games."""

    openings = []
    with open(path, encoding="utf-8") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            openings.append(game.end().board())
    if games // 2 > len(openings):
        raise ValueError(f"games must be at most twice the openings, received: {games} games, {len(openings)} openings in {path}")

    return random.Random(seed).sample(openings, games // 2)


def _match(args: argparse.Namespace, choose: Mover, device: torch.device) -> dict:
    """
    Returns the match report against another checkpoint, or against Stockfish at each --elo level.

    Note: against Stockfish, a second Stockfish at full strength evaluates the final position of every draw by repetition, the fifty-move
    rule or --max-plies, and each level is scored twice: as played, and with the draws that were won for the engine counted as wins.
    """

    openings = _openings(args.openings, args.games, args.seed)
    engine_name = f"{args.checkpoint} depth {args.depth}"
    if args.opponent is not None:
        depth = args.opponent_depth or args.depth
        opponent = partial(choose_move, evaluator=ValueNetEvaluator(load_value_net(args.opponent, device=device)), depth=depth)
        games = play_match(choose, opponent, openings, max_plies=args.max_plies)
        if args.pgn is not None:
            _write_pgn(args.pgn, [(games, engine_name, f"{args.opponent} depth {depth}")])
        return {"opponent": str(args.opponent), "opponent_depth": depth} | _result(games)

    levels, played = [], []
    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish)) as stockfish, chess.engine.SimpleEngine.popen_uci(str(args.stockfish)) as analyst:

        def stockfish_move(board: chess.Board) -> chess.Move:
            move = stockfish.play(board, chess.engine.Limit(time=args.movetime)).move
            if move is None:
                raise ValueError(f"Stockfish must return a move, received: None for {board.fen()}")
            return move

        for level in args.elo:
            stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": level})
            games = play_match(choose, stockfish_move, openings, max_plies=args.max_plies)
            result = _result(games, level)
            evaluations = [_draw_eval(analyst, game, args.eval_depth) for game in games if game.termination in _EVALUATED_DRAWS]
            won = sum(_won(evaluation, args.won_cp) for evaluation in evaluations)
            converted = _score(result["wins"] + won, result["draws"] - won, result["losses"], level)
            levels.append({"elo": level} | result | {"draw_evals": evaluations, "won_draws": won, "won_draws_as_wins": converted})
            played.append((games, engine_name, f"Stockfish UCI_Elo {level}"))

    if args.pgn is not None:
        _write_pgn(args.pgn, played)
    return {"stockfish": str(args.stockfish), "levels": levels}


def main(argv: list[str] | None = None) -> None:
    """
    Evaluates a chess checkpoint on puzzles or in a match and prints a JSON report.

    Note: the report's settings hold every argument.
    Note: nothing else may be printed to stdout.
    """

    args = _parse_args(argv)
    device = resolve_device(args.device)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()} | {"device": str(device)}
    choose = partial(choose_move, evaluator=ValueNetEvaluator(load_value_net(args.checkpoint, device=device)), depth=args.depth)
    report = _puzzles(args, choose) if args.mode == "puzzles" else _match(args, choose, device)
    print(json.dumps({"mode": args.mode, "depth": args.depth, "settings": settings, **report}, indent=2))


if __name__ == "__main__":
    main()
