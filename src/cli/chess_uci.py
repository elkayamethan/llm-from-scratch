import argparse
import sys

from pathlib import Path
from chess_engine import ValueNetEvaluator, load_value_net, run_uci
from common.device import resolve_device


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a chess value network over UCI on stdin and stdout.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a chess checkpoint written by 'train'")
    parser.add_argument("--device", default=None, help="default is the available accelerator")
    parser.add_argument("--depth", type=int, choices=[1, 2], default=1, help="plies searched")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Runs a UCI session on stdin and stdout with the value network of a checkpoint

    Note: nothing else may be printed to stdout.
    """

    args = _parse_args(argv)
    model = load_value_net(args.checkpoint, device=resolve_device(args.device))
    run_uci(ValueNetEvaluator(model), sys.stdin.readline, sys.stdout, depth=args.depth)


if __name__ == "__main__":
    main()
