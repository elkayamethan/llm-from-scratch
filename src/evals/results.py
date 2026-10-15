import hashlib
import json
import torch

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from lm_eval.utils import handle_non_serializable, make_table
from common.checkpoint import stored_run_config


def _sha256(path: Path) -> str:
    """Returns the hex sha256 of the file at path, read in 16 MiB blocks"""

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)

    return digest.hexdigest()


def checkpoint_id(path: Path) -> dict[str, Any]:
    """
    Returns what identifies a checkpoint (path, size, sha256, run name, global step and its last val loss)

    Note: the file is memory-mapped.
    """

    state: dict = torch.load(path, map_location="cpu", mmap=True)
    cfg = stored_run_config(state)
    history = state.get("history")

    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "run_name": cfg.run_name,
        "global_step": state.get("global_step"),
        "epoch": state.get("epoch"),
        "last_val_loss": history["val_loss"][-1] if history and history.get("val_loss") else None,
        "model": cfg.model.model_dump(mode="json"),
    }


def write_results(out_dir: Path, results: Mapping[str, Any], results_id: Mapping[str, Any]) -> None:
    """
    Writes samples_<task>.jsonl for every task with logged samples, results.md (lm-eval's table), and results.json (lm-eval's results without the samples, plus id)

    Note: results.json is written last, so it exists only for a complete export.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    for task, samples in (results.get("samples") or {}).items():
        lines = [json.dumps(sample, default=handle_non_serializable, ensure_ascii=False) for sample in samples]
        (out_dir / f"samples_{task}.jsonl").write_text("".join(line + "\n" for line in lines))

    (out_dir / "results.md").write_text(make_table(results) + "\n")

    summary = {"id": results_id, **{key: value for key, value in results.items() if key != "samples"}}
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=handle_non_serializable) + "\n")


def comparison_table(named_results: Mapping[str, Mapping[str, Any]]) -> str:
    """
    Returns a markdown table with one row per (task, metric) and one column per named results.json, each cell 'value ± stderr'.

    Note: the stderr is shown only when it is a number (lm-eval writes "N/A" when bootstrapping is skipped).
    """

    rows: list[tuple[str, str]] = []
    for results in named_results.values():
        for task, metrics in results["results"].items():
            for key, value in metrics.items():
                is_metric = isinstance(value, (int, float)) and not isinstance(value, bool)
                if is_metric and key != "sample_len" and "_stderr," not in key and (task, key) not in rows:
                    rows.append((task, key))

    names = list(named_results)
    lines = [f"| Task | Metric | {' | '.join(names)} |", "|" + "---|" * (len(names) + 2)]
    for task, key in rows:
        cells = []
        for name in names:
            metrics = named_results[name]["results"].get(task, {})
            value = metrics.get(key)
            if value is None:
                cells.append("")
                continue
            stderr = metrics.get(key.replace(",", "_stderr,", 1))
            cells.append(f"{value:.4f}" + (f" ± {stderr:.4f}" if isinstance(stderr, float) else ""))
        lines.append(f"| {task} | {key.removesuffix(',none')} | {' | '.join(cells)} |")

    return "\n".join(lines) + "\n"
