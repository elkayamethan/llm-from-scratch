import shutil
from pathlib import Path

import pytest
import torch
import yaml

from architecture.models import GPT
from cli.prepare_fineweb_edu import write_splits
from cli.pretrain import _check_fresh_run_dir, _check_resumable, _prune_checkpoints, main
from common.checkpoint import load_checkpoint
from common.config.schemas import GPTConfig, RunConfig


def _state_of(cfg: RunConfig) -> dict:
    return {"run_cfg_class": "RunConfig", "run_cfg": cfg.model_dump(mode="json")}


def test_check_resumable_reports_changed_training_field(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    state = _state_of(cfg)
    _check_resumable(state, cfg)
    state["run_cfg"]["training"]["max_lr"] = 5e-4
    with pytest.raises(ValueError, match=r"training\.max_lr: checkpoint=0\.0005, config=0\.001") as excinfo:
        _check_resumable(state, cfg)
    assert "warmup_steps" not in str(excinfo.value) and "model." not in str(excinfo.value)


def test_check_resumable_reports_changed_model_field(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    state = _state_of(cfg)
    state["run_cfg"]["model"]["n_transformer_layers"] = 3
    with pytest.raises(ValueError, match=r"model\.n_transformer_layers: checkpoint=3, config=2"):
        _check_resumable(state, cfg)


def test_check_resumable_rejects_changed_seed(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    state = _state_of(cfg)
    state["run_cfg"]["seed"] = 2
    with pytest.raises(ValueError, match="seed"):
        _check_resumable(state, cfg)


def test_check_resumable_ignores_host_fields(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    state = _state_of(cfg)
    state["run_cfg"].update(resume_from=str(tmp_path / "x.pt"), device="cuda", num_workers=8,
                            pin_memory=True, keep_last=1,
                            data_dir="/other/host/data", checkpoint_dir="/other/host/ckpt")
    _check_resumable(state, cfg)


@pytest.mark.parametrize("dump_of", ["model", "run"])
def test_check_resumable_rejects_other_class(tmp_path: Path, tiny_model_cfg, tiny_train_cfg, dump_of: str) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    dump = tiny_model_cfg.model_dump(mode="json") if dump_of == "model" else cfg.model_dump(mode="json")
    state = {"run_cfg_class": "GPTConfig", "run_cfg": dump}
    with pytest.raises(ValueError, match="must be 'RunConfig', received: GPTConfig"):
        _check_resumable(state, cfg)


def test_fresh_run_dir_accepts_missing_or_unrelated(tmp_path: Path) -> None:
    _check_fresh_run_dir(tmp_path / "does-not-exist")
    (tmp_path / "notes.txt").write_text("unrelated")
    (tmp_path / "step_000010.pt.tmp").write_bytes(b"")
    _check_fresh_run_dir(tmp_path)


@pytest.mark.parametrize("name", ["step_000010.pt", "final.pt"])
def test_fresh_run_dir_rejects_existing_checkpoints(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"")
    with pytest.raises(FileExistsError, match=name.replace(".", r"\.")):
        _check_fresh_run_dir(tmp_path)


def test_prune_keeps_newest(tmp_path: Path) -> None:
    for step in (10, 20, 30, 40, 50):
        (tmp_path / f"step_{step:06d}.pt").write_bytes(b"")
    (tmp_path / "final.pt").write_bytes(b"")
    _prune_checkpoints(tmp_path, keep_last=3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["final.pt", "step_000030.pt", "step_000040.pt", "step_000050.pt"]


def _write_run(tmp_path: Path, tiny_model_cfg, resume_from: Path | None) -> Path:
    data_dir = tmp_path / "data"
    if not data_dir.exists():
        docs = [f"Sample text number {i}, repeated words " * 8 for i in range(300)]
        write_splits(docs, data_dir, val_tokens=400, num_workers=2, source="unit", shards=[])
    doc = {
        "run_name": "e2e", "seed": 3, "data_dir": str(data_dir), "checkpoint_dir": str(tmp_path / "ckpt"),
        "resume_from": None if resume_from is None else str(resume_from), "device": "cpu", "keep_last": 2,
        "model": {**tiny_model_cfg.model_dump(), "vocab_size": 50304},
        "training": {
            "n_epochs": 1, "batch_size": 4, "grad_accum_steps": 2, "max_lr": 1e-3, "min_lr": 1e-4,
            "warmup_steps": 2, "weight_decay": 0.1, "use_bf16": False, "compile": False,
            "eval_freq": 6, "eval_batches": 1, "checkpoint_freq": 6, "log_freq": 2,
        },
    }
    path = tmp_path / ("resume.yaml" if resume_from else "run.yaml")
    path.write_text(yaml.safe_dump(doc))
    return path


def test_end_to_end_with_resume(tmp_path: Path, tiny_model_cfg) -> None:
    main(["--config", str(_write_run(tmp_path, tiny_model_cfg, None))])
    run_dir = tmp_path / "ckpt" / "e2e"
    final = run_dir / "final.pt"
    assert final.is_file()
    steps = sorted(run_dir.glob("step_*.pt"))
    assert len(steps) == 2
    uninterrupted = tmp_path / "final_uninterrupted.pt"
    shutil.copy(final, uninterrupted)

    main(["--config", str(_write_run(tmp_path, tiny_model_cfg, steps[0]))])
    mcfg = GPTConfig(**{**tiny_model_cfg.model_dump(), "vocab_size": 50304})
    a, b = GPT(mcfg), GPT(mcfg)
    state_a = load_checkpoint(uninterrupted, model=a)
    state_b = load_checkpoint(final, model=b)
    assert state_a["global_step"] == state_b["global_step"]
    assert state_a["history"]["lr"] == state_b["history"]["lr"]
    assert state_a["history"]["eval_steps"] == state_b["history"]["eval_steps"]
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), name

    before = {p.name: p.stat().st_mtime_ns for p in run_dir.iterdir()}
    with pytest.raises(FileExistsError, match="resume_from is unset"):
        main(["--config", str(tmp_path / "run.yaml")])
    assert {p.name: p.stat().st_mtime_ns for p in run_dir.iterdir()} == before


def test_check_resumable_rejects_other_world_size(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    state = _state_of(cfg.model_copy(update={"training": tiny_train_cfg.model_copy(update={"world_size": 2})}))
    with pytest.raises(ValueError, match=r"training\.world_size: checkpoint=2, config=1"):
        _check_resumable(state, cfg)


def test_checkpoint_without_world_size_counts_as_one_process(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    legacy = _state_of(cfg)
    del legacy["run_cfg"]["training"]["world_size"]
    _check_resumable(legacy, cfg)
    two = cfg.model_copy(update={"training": tiny_train_cfg.model_copy(update={"world_size": 2})})
    with pytest.raises(ValueError, match=r"training\.world_size: checkpoint=1, config=2"):
        _check_resumable(legacy, two)


def _write_config(tmp_path: Path, run_name: str, model: dict, *, resume_from: Path | None = None, **training) -> Path:
    data_dir = tmp_path / "data"
    if not data_dir.exists():
        docs = [f"Sample text number {i}, repeated words " * 8 for i in range(120)]
        write_splits(docs, data_dir, val_tokens=400, num_workers=2, source="unit", shards=[])
    doc = {
        "run_name": run_name, "seed": 3, "data_dir": str(data_dir), "checkpoint_dir": str(tmp_path / "ckpt"),
        "resume_from": None if resume_from is None else str(resume_from), "device": "cpu", "keep_last": 2,
        "model": model,
        "training": {
            "n_epochs": 1, "batch_size": 4, "grad_accum_steps": 1, "max_lr": 1e-3, "min_lr": 1e-4,
            "warmup_steps": 2, "weight_decay": 0.1, "use_bf16": False, "compile": False,
            "eval_freq": 6, "eval_batches": 2, "checkpoint_freq": 6, "log_freq": 2, **training,
        },
    }
    path = tmp_path / f"{run_name}-{'resume' if resume_from else 'run'}.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _load_final(path: Path, model: dict) -> tuple[GPT, dict]:
    net = GPT(GPTConfig.model_validate(model))
    return net, load_checkpoint(path, model=net)


def test_two_process_run_matches_single_process_and_resumes_exactly(tmp_path: Path, tiny_model_cfg, master_env: None) -> None:
    model = {**tiny_model_cfg.model_dump(), "vocab_size": 50304}
    main(["--config", str(_write_config(tmp_path, "single", model, grad_accum_steps=2))])
    main(["--config", str(_write_config(tmp_path, "ddp", model, grad_accum_steps=1, world_size=2))])

    single, single_state = _load_final(tmp_path / "ckpt" / "single" / "final.pt", model)
    ddp, ddp_state = _load_final(tmp_path / "ckpt" / "ddp" / "final.pt", model)
    assert ddp_state["run_cfg"]["training"]["world_size"] == 2
    assert ddp_state["global_step"] == single_state["global_step"]
    assert ddp_state["history"]["lr"] == single_state["history"]["lr"]
    assert ddp_state["history"]["val_loss"] == pytest.approx(single_state["history"]["val_loss"], rel=1e-5)
    for (name, a), (_, b) in zip(single.named_parameters(), ddp.named_parameters()):
        assert torch.allclose(a, b, rtol=1e-4, atol=5e-6), name

    run_dir = tmp_path / "ckpt" / "ddp"
    uninterrupted = tmp_path / "ddp_uninterrupted.pt"
    shutil.copy(run_dir / "final.pt", uninterrupted)
    oldest = sorted(run_dir.glob("step_*.pt"))[0]
    main(["--config", str(_write_config(tmp_path, "ddp", model, grad_accum_steps=1, world_size=2, resume_from=oldest))])
    a, state_a = _load_final(uninterrupted, model)
    b, state_b = _load_final(run_dir / "final.pt", model)
    assert state_a["history"] == state_b["history"] | {"tokens_per_sec": state_a["history"]["tokens_per_sec"]}
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), name


def test_checkpoint_from_before_the_architecture_tag_resumes(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                    model=tiny_model_cfg, training=tiny_train_cfg)
    legacy = _state_of(cfg)
    del legacy["run_cfg"]["model"]["architecture"]
    del legacy["run_cfg"]["training"]["world_size"]
    _check_resumable(legacy, cfg)
