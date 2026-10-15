import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lm_eval")

import torch
import yaml
from langdetect import DetectorFactory
from torch.optim import AdamW

from _models import scrambled  # pyright: ignore[reportMissingImports]
from architecture.models import Scratch
from cli.eval_lm import main
from cli.eval_report import main as report
from common.checkpoint import save_checkpoint
from common.config.schemas import RunConfig, ScratchConfig, TrainingConfig
from data.tokenizer import ChatMLTokenizer, GPT2Tokenizer
from inference import continuation_logprobs, generate
from training import param_groups

DOCS = [
    {"question": "The sky is", "choices": ["blue", "green"], "label": 0},
    {"question": "Two plus two is", "choices": ["four", "five", "six"], "label": 0},
    {"question": "Fire is", "choices": ["cold", "hot"], "label": 1},
]


def _checkpoint(tmp_path: Path, train_cfg: TrainingConfig, **overrides: Any) -> tuple[Path, Scratch]:
    torch.manual_seed(0)
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=64, embedding_dim=32, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=48, vocab_size=50304, tokenizer_vocab_size=50257, attention_impl="manual",
    ) | overrides
    cfg = ScratchConfig(**kwargs)
    model = scrambled(Scratch(cfg))
    run_cfg = RunConfig(run_name="tiny", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=cfg, training=train_cfg)
    save_checkpoint(tmp_path / "final.pt", model=model, optimizer=AdamW(param_groups(model, 0.1)), global_step=7, epoch=1, run_cfg=run_cfg)
    return tmp_path / "final.pt", model


def _tasks_dir(tmp_path: Path) -> Path:
    """Writes two offline tasks over DOCS: tiny_mc (multiple choice, acc) and tiny_gen (generation until a newline, exact_match)"""
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "docs.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in DOCS))
    common = {
        "dataset_path": "json", "test_split": "test", "metadata": {"version": 1.0},
        "dataset_kwargs": {"data_files": {"test": str(tasks / "docs.jsonl")}, "cache_dir": str(tmp_path / "hf-cache")},
    }
    (tasks / "tiny_mc.yaml").write_text(yaml.safe_dump({
        "task": "tiny_mc", **common, "output_type": "multiple_choice", "doc_to_text": "{{question}}", "doc_to_choice": "{{choices}}",
        "doc_to_target": "label", "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
    }))
    (tasks / "tiny_gen.yaml").write_text(yaml.safe_dump({
        "task": "tiny_gen", **common, "output_type": "generate_until", "doc_to_text": "{{question}}", "doc_to_target": "{{choices[label]}}",
        "generation_kwargs": {"until": ["\n"], "max_gen_toks": 6, "do_sample": False},
        "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
    }))
    return tasks


def _run(tmp_path: Path, checkpoint: Path, *extra: str) -> dict[str, Any]:
    main(["--checkpoint", str(checkpoint), "--out-dir", str(tmp_path / "out"), "--tasks-dir", str(_tasks_dir(tmp_path)), "--device", "cpu", "--bootstrap-iters", "0", *extra])
    return json.loads((tmp_path / "out" / "results.json").read_text())


def test_eval_lm_writes_results_samples_and_id(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    checkpoint, _ = _checkpoint(tmp_path, tiny_train_cfg)
    summary = _run(tmp_path, checkpoint, "--tasks", "tiny_mc", "--limit", "2")
    results_id = summary["id"]
    assert set(results_id) == {"checkpoint", "settings", "generation"}
    assert results_id["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert (results_id["checkpoint"]["run_name"], results_id["checkpoint"]["global_step"]) == ("tiny", 7)
    assert results_id["settings"] == {"device": "cpu", "chat_template": None, "batch_tokens": 4096, "gen_batch_size": 32}
    assert summary["lm_eval_version"] == "0.4.13" and summary["n-samples"]["tiny_mc"] == {"original": len(DOCS), "effective": 2}
    assert "acc,none" in summary["results"]["tiny_mc"] and "samples" not in summary
    assert len((tmp_path / "out" / "samples_tiny_mc.jsonl").read_text().splitlines()) == 2
    assert "tiny_mc" in (tmp_path / "out" / "results.md").read_text()
    assert DetectorFactory.seed == 0


def test_eval_lm_accuracy_is_the_share_of_documents_whose_answer_scores_highest(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    checkpoint, model = _checkpoint(tmp_path, tiny_train_cfg)
    summary = _run(tmp_path, checkpoint, "--tasks", "tiny_mc")
    tok, correct = GPT2Tokenizer(), 0
    for doc in DOCS:
        scores = continuation_logprobs(model, [(tok.encode(doc["question"]), tok.encode(" " + choice)) for choice in doc["choices"]], 64)
        correct += max(range(len(scores)), key=lambda i: scores[i][0]) == doc["label"]
    assert summary["results"]["tiny_mc"]["acc,none"] == pytest.approx(correct / len(DOCS))


def test_eval_lm_chat_generates_from_the_template_and_cuts_at_until(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    checkpoint, model = _checkpoint(tmp_path, tiny_train_cfg, tokenizer_vocab_size=50259, document_end_id=50256)
    summary = _run(tmp_path, checkpoint, "--tasks", "tiny_gen", "--chat")
    tok = ChatMLTokenizer()
    for line in (tmp_path / "out" / "samples_tiny_gen.jsonl").read_text().splitlines():
        sample = json.loads(line)
        prompt = tok.render([{"role": "user", "content": DOCS[sample["doc_id"]]["question"]}])
        tokens = generate(model, [tok.encode_chat(prompt)], 64, 6, stop_ids={50256, 50258}, use_cache=True)[0]
        assert sample["arguments"][0][0] == prompt
        assert sample["filtered_resps"][0] == tok.decode([t for t in tokens if t not in (50256, 50258)]).split("\n")[0]
    assert summary["id"]["settings"]["chat_template"] == "chatml"
    assert summary["id"]["generation"]["requests"] == len(DOCS)


def test_eval_lm_refuses_to_overwrite_results(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "results.json").write_text("{}")
    with pytest.raises(FileExistsError, match="out_dir must not hold results.json already"):
        main(["--checkpoint", "unused.pt", "--tasks", "tiny_mc", "--out-dir", str(tmp_path / "out")])


def test_eval_lm_chat_needs_a_chat_model(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    checkpoint, _ = _checkpoint(tmp_path, tiny_train_cfg)
    with pytest.raises(ValueError, match="--chat needs a model with ChatML's tokenizer, received: a model with 50257 token ids"):
        _run(tmp_path, checkpoint, "--tasks", "tiny_gen", "--chat")


@pytest.mark.parametrize("extra, message", [
    (["--tasks", " , "], "--tasks must name at least one task, received: ' , '"),
    (["--tasks", "a", "--limit", "0"], "--limit must be > 0, received: 0"),
    (["--tasks", "a", "--batch-tokens", "0"], "--batch-tokens must be > 0, received: 0"),
    (["--tasks", "a", "--gen-batch-size", "0"], "--gen-batch-size must be > 0, received: 0"),
    (["--tasks", "a", "--bootstrap-iters", "-1"], "--bootstrap-iters must be >= 0, received: -1"),
])
def test_eval_lm_rejects_invalid_arguments(extra: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--checkpoint", "unused.pt", "--out-dir", "unused", *extra])
    assert message in capsys.readouterr().err


def test_eval_report_tabulates_every_metric_of_every_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for name, acc in (("small", 0.25), ("large", 0.5)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(json.dumps({"results": {
            "hellaswag": {"alias": "hellaswag", "acc,none": acc, "acc_stderr,none": 0.01, "acc_norm,none": acc + 0.1, "acc_norm_stderr,none": "N/A"},
        }}))
    report([str(tmp_path / "small" / "results.json"), str(tmp_path / "large" / "results.json")])
    assert capsys.readouterr().out.splitlines() == [
        "| Task | Metric | small | large |",
        "|---|---|---|---|",
        "| hellaswag | acc | 0.2500 ± 0.0100 | 0.5000 ± 0.0100 |",
        "| hellaswag | acc_norm | 0.3500 | 0.6000 |",
    ]
