import argparse

from pathlib import Path
from langdetect import DetectorFactory
from lm_eval.evaluator import simple_evaluate
from lm_eval.tasks.manager import TaskManager
from lm_eval.utils import make_table
from common.device import resolve_device
from data.tokenizer import ChatMLTokenizer
from evals import HarnessLM, checkpoint_id, write_results
from inference import load_model, tokenizer_for


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on lm-eval tasks, writes results.json, results.md and samples_<task>.jsonl.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="path to checkpoint")
    parser.add_argument("--tasks", required=True, help="lm-eval task names seperated by commas")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory, must not already hold results.json")
    parser.add_argument("--limit", type=int, default=None, help="the first N documents of each task (for test runs)")
    parser.add_argument("--chat", action="store_true", help="wrap prompts in the ChatML template")
    parser.add_argument("--device", default=None, help="default = available accelerator")
    parser.add_argument("--batch-tokens", type=int, default=4096, help="padded positions per scoring batch")
    parser.add_argument("--gen-batch-size", type=int, default=32, help="prompts per generation batch")
    parser.add_argument("--tasks-dir", type=Path, default=None, help="read task configs from this directory only (replaces lm-eval's tasks)")
    parser.add_argument("--bootstrap-iters", type=int, default=100000, help="bootstrap resamples for the standard errors, 0 skips them")
    args = parser.parse_args(argv)

    raw_tasks = args.tasks
    args.tasks = [name.strip() for name in raw_tasks.split(",") if name.strip()]
    if not args.tasks:
        parser.error(f"--tasks must name at least one task, received: {raw_tasks!r}")
    if args.limit is not None and args.limit <= 0:
        parser.error(f"--limit must be > 0, received: {args.limit}")
    if args.batch_tokens <= 0:
        parser.error(f"--batch-tokens must be > 0, received: {args.batch_tokens}")
    if args.gen_batch_size <= 0:
        parser.error(f"--gen-batch-size must be > 0, received: {args.gen_batch_size}")
    if args.bootstrap_iters < 0:
        parser.error(f"--bootstrap-iters must be >= 0, received: {args.bootstrap_iters}")

    return args


def main(argv: list[str] | None = None) -> None:
    """
    Evaluates one checkpoint on lm-eval tasks and writes the results

    Note: IFEval's langdetect is seeded with 0 here.
    """

    args = _parse_args(argv)
    if (args.out_dir / "results.json").exists():
        raise FileExistsError(f"out_dir must not hold results.json already, received: {args.out_dir}")

    device = resolve_device(args.device)
    model, cfg = load_model(args.checkpoint, device=device)
    tokenizer = tokenizer_for(cfg.model)
    if args.chat and not isinstance(tokenizer, ChatMLTokenizer):
        raise ValueError(f"--chat needs a model with ChatML's tokenizer, received: a model with {tokenizer.vocab_size} token ids")

    DetectorFactory.seed = 0
    lm = HarnessLM(model, tokenizer, cfg.model.context_length, max_batch_tokens=args.batch_tokens, generation_batch_size=args.gen_batch_size)
    task_manager = TaskManager() if args.tasks_dir is None else TaskManager(include_path=str(args.tasks_dir), include_defaults=False)

    results = simple_evaluate(
        model=lm,
        tasks=args.tasks,
        limit=args.limit,
        apply_chat_template=args.chat,
        log_samples=True,
        bootstrap_iters=args.bootstrap_iters,
        task_manager=task_manager,
    )
    assert results is not None, "simple_evaluate returns results on rank 0, and a single process is rank 0"

    results_id = {
        "checkpoint": checkpoint_id(args.checkpoint),
        "settings": {
            "device": str(device),
            "chat_template": "chatml" if args.chat else None,
            "batch_tokens": args.batch_tokens,
            "gen_batch_size": args.gen_batch_size,
        },
        "generation": lm.generation_stats,
    }
    write_results(args.out_dir, results, results_id)
    print(make_table(results))


if __name__ == "__main__":
    main()
