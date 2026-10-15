import argparse
import json

from pathlib import Path
from evals import comparison_table


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare results.json files from eval-lm, or lm-eval's own, in one markdown table.")
    parser.add_argument("results", type=Path, nargs="+", help="results.json files, one column each")
    parser.add_argument("--names", default=None, help="column names seperated by commas, default is each file's parent directory name")
    args = parser.parse_args(argv)

    args.names = [path.parent.name for path in args.results] if args.names is None else [name.strip() for name in args.names.split(",")]
    if len(args.names) != len(args.results):
        parser.error(f"--names must give one name per results file, received: {len(args.names)} names for {len(args.results)} files")

    return args


def main(argv: list[str] | None = None) -> None:
    """Prints a markdown table with one row per task and metric and one column per results file"""

    args = _parse_args(argv)
    named_results = {name: json.loads(path.read_text()) for name, path in zip(args.names, args.results)}
    print(comparison_table(named_results), end="")


if __name__ == "__main__":
    main()
