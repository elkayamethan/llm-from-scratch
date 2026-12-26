import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from pydantic import TypeAdapter
from torch.utils.data import DataLoader

from architecture.models import GPT, ChessNet, Scratch, build_model
from cli.prepare_fineweb_edu import write_splits
from cli.prepare_tulutalk import prepare
from cli.train import _check_data, _check_fresh_run_dir, _check_initializable, _check_resumable, _datasets, _load_meta, _prune_checkpoints, main
from common.checkpoint import load_checkpoint
from common.config import load_config
from common.config.schemas import ChessConfig, GPTConfig, ModelConfig, RunConfig, ScratchConfig
from common.paths import CONFIGS_DIR
from data import SFTDataset
from data.board import BoardDataset, result_outcomes, write_board_meta, write_board_split
from training.loss import dataloader_loss
from training.trainer import _as_eval_loader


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
    state["run_cfg"].update(resume_from=str(tmp_path / "x.pt"), init_from=str(tmp_path / "pre.pt"), device="cuda", num_workers=8,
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


def _load_final(path: Path, model: dict) -> tuple[torch.nn.Module, dict]:
    net = build_model(TypeAdapter(ModelConfig).validate_python(model))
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


def _scratch_model(**overrides: Any) -> dict[str, Any]:
    return dict(
        architecture="scratch", context_length=16, embedding_dim=32, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=64, vocab_size=50304, tokenizer_vocab_size=50257, attention_impl="manual",
    ) | overrides


def test_check_data_for_gpt2_allows_padding(tiny_model_cfg) -> None:
    _check_data(tiny_model_cfg.model_copy(update={"vocab_size": 50304}), {"vocab_size": 50257})
    with pytest.raises(ValueError, match="vocab_size"):
        _check_data(tiny_model_cfg, {"vocab_size": 50257})


def test_check_data_for_scratch_needs_the_exact_tokenizer_vocabulary() -> None:
    _check_data(ScratchConfig(**_scratch_model()), {"vocab_size": 50257})
    for tokenizer_vocab_size in (50000, 50300):
        with pytest.raises(ValueError, match=f"tokenizer_vocab_size must equal the dataset vocab_size, received: model.tokenizer_vocab_size={tokenizer_vocab_size}, meta.vocab_size=50257"):
            _check_data(ScratchConfig(**_scratch_model(tokenizer_vocab_size=tokenizer_vocab_size)), {"vocab_size": 50257})


def test_scratch_end_to_end_with_resume(tmp_path: Path) -> None:
    model = _scratch_model()
    main(["--config", str(_write_config(tmp_path, "scratch", model, grad_accum_steps=2))])
    run_dir = tmp_path / "ckpt" / "scratch"
    uninterrupted = tmp_path / "scratch_uninterrupted.pt"
    shutil.copy(run_dir / "final.pt", uninterrupted)
    oldest = sorted(run_dir.glob("step_*.pt"))[0]
    main(["--config", str(_write_config(tmp_path, "scratch", model, grad_accum_steps=2, resume_from=oldest))])

    a, state_a = _load_final(uninterrupted, model)
    b, state_b = _load_final(run_dir / "final.pt", model)
    assert isinstance(a, Scratch) and state_a["history"]["val_loss"][0] == pytest.approx(10.825, abs=0.2)
    assert state_a["history"]["lr"] == state_b["history"]["lr"]
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), name


def test_scratch_smoke_config_loads() -> None:
    cfg = load_config(CONFIGS_DIR / "scratch-smoke-mps.yaml", RunConfig)
    assert isinstance(cfg.model, ScratchConfig) and cfg.model.attention_impl == "sdpa"
    assert cfg.model.tokenizer_vocab_size == 50257 and cfg.model.vocab_size == 50304


_SFT_META = {"format": "sft", "vocab_size": 50259, "eot_id": 50256, "mask_dtype": "uint8"}


def _sft_model(**overrides: Any) -> dict[str, Any]:
    return _scratch_model(tokenizer_vocab_size=50259, document_end_id=50256) | overrides


def test_check_data_accepts_sft_data_for_a_document_masked_scratch_model() -> None:
    _check_data(ScratchConfig(**_sft_model()), _SFT_META)


def test_check_data_rejects_sft_data_for_a_model_that_does_not_mask_documents(tiny_model_cfg) -> None:
    message = "SFT data needs a Scratch model whose document_end_id is the dataset eot_id, received: document_end_id={}, meta.eot_id=50256"
    for model, shown in ((ScratchConfig(**_sft_model(document_end_id=None)), None), (ScratchConfig(**_sft_model(document_end_id=0)), 0),
                         (tiny_model_cfg.model_copy(update={"vocab_size": 50304}), None)):
        with pytest.raises(ValueError, match=message.format(shown)):
            _check_data(model, _SFT_META)


def test_check_data_rejects_a_mask_dtype_other_than_uint8() -> None:
    with pytest.raises(ValueError, match="meta.json mask_dtype must be 'uint8', received: uint16"):
        _check_data(ScratchConfig(**_sft_model()), _SFT_META | {"mask_dtype": "uint16"})


def test_check_data_rejects_an_unknown_format() -> None:
    with pytest.raises(ValueError, match="meta.json format must be 'tokens' or 'sft', received: jsonl"):
        _check_data(ScratchConfig(**_sft_model()), _SFT_META | {"format": "jsonl"})


def _run_cfg(tmp_path: Path, model: dict[str, Any], tiny_train_cfg) -> RunConfig:
    return RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path,
                     model=TypeAdapter(ModelConfig).validate_python(model), training=tiny_train_cfg)


def test_check_initializable_allows_the_vocabulary_mask_and_attention_impl_to_change(tmp_path: Path, tiny_train_cfg) -> None:
    pretrained = _run_cfg(tmp_path, _scratch_model(), tiny_train_cfg)
    stored = _check_initializable(_state_of(pretrained), _run_cfg(tmp_path, _sft_model(attention_impl="sdpa"), tiny_train_cfg))
    assert isinstance(stored, ScratchConfig) and stored.tokenizer_vocab_size == 50257


def test_check_initializable_reports_a_different_network(tmp_path: Path, tiny_train_cfg) -> None:
    pretrained = _run_cfg(tmp_path, _scratch_model(), tiny_train_cfg)
    with pytest.raises(ValueError, match=r"init_from's model must match model outside tokenizer_vocab_size, document_end_id and attention_impl, received: n_transformer_layers: checkpoint=2, config=3"):
        _check_initializable(_state_of(pretrained), _run_cfg(tmp_path, _sft_model(n_transformer_layers=3), tiny_train_cfg))


def test_check_initializable_rejects_another_architecture(tmp_path: Path, tiny_model_cfg, tiny_train_cfg) -> None:
    pretrained = _run_cfg(tmp_path, {**tiny_model_cfg.model_dump(), "vocab_size": 50304}, tiny_train_cfg)
    with pytest.raises(ValueError, match="architecture: checkpoint='gpt2', config='scratch'"):
        _check_initializable(_state_of(pretrained), _run_cfg(tmp_path, _sft_model(), tiny_train_cfg))


def test_check_initializable_rejects_a_smaller_tokenizer_vocabulary(tmp_path: Path, tiny_train_cfg) -> None:
    pretrained = _run_cfg(tmp_path, _sft_model(), tiny_train_cfg)
    with pytest.raises(ValueError, match="model.tokenizer_vocab_size must be >= the checkpoint's, received: checkpoint=50259, config=50257"):
        _check_initializable(_state_of(pretrained), _run_cfg(tmp_path, _scratch_model(), tiny_train_cfg))


def test_check_initializable_rejects_another_config_class(tmp_path: Path, tiny_train_cfg) -> None:
    state = {"run_cfg_class": "ScratchConfig", "run_cfg": _scratch_model()}
    with pytest.raises(ValueError, match="must be 'RunConfig', received: ScratchConfig"):
        _check_initializable(state, _run_cfg(tmp_path, _sft_model(), tiny_train_cfg))


def test_sft_rows_hold_one_more_token_than_the_context(tmp_path: Path, tiny_train_cfg) -> None:
    prepare(_sft_conversations(), tmp_path, val_per_mille=100, num_workers=1, source="unit", revision="r", shards=[])
    cfg = _run_cfg(tmp_path, _sft_model(), tiny_train_cfg)
    train, val = _datasets(cfg, json.loads((tmp_path / "meta.json").read_text()))
    assert isinstance(train, SFTDataset) and isinstance(val, SFTDataset)
    assert train.row_length == val.row_length == cfg.model.context_length + 1
    assert train[0][0].shape == val[0][1].shape == (cfg.model.context_length,)


def _sft_conversations() -> list[list[dict[str, str]]]:
    return [[{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i % 7}"}] for i in range(200)]


def _write_sft_config(tmp_path: Path, run_name: str, *, init_from: Path, resume_from: Path | None = None) -> Path:
    data_dir = tmp_path / "sft-data"
    if not data_dir.exists():
        prepare(_sft_conversations(), data_dir, val_per_mille=100, num_workers=2, source="unit", revision="r", shards=[])
    doc = {
        "run_name": run_name, "seed": 3, "data_dir": str(data_dir), "checkpoint_dir": str(tmp_path / "ckpt"),
        "init_from": str(init_from), "resume_from": None if resume_from is None else str(resume_from),
        "device": "cpu", "keep_last": 2, "model": _sft_model(),
        "training": {
            "n_epochs": 1, "batch_size": 4, "grad_accum_steps": 2, "max_lr": 1e-3, "min_lr": 1e-4,
            "warmup_steps": 2, "weight_decay": 0.0, "use_bf16": False, "compile": False,
            "eval_freq": 6, "eval_batches": 2, "checkpoint_freq": 6, "log_freq": 2,
        },
    }
    path = tmp_path / f"{run_name}-{'resume' if resume_from else 'run'}.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_fine_tuning_starts_from_the_pretrained_weights_and_resumes_exactly(tmp_path: Path) -> None:
    main(["--config", str(_write_config(tmp_path, "pre", _scratch_model()))])
    pretrained = tmp_path / "ckpt" / "pre" / "final.pt"
    main(["--config", str(_write_sft_config(tmp_path, "sft", init_from=pretrained))])

    run_dir = tmp_path / "ckpt" / "sft"
    uninterrupted = tmp_path / "sft_uninterrupted.pt"
    shutil.copy(run_dir / "final.pt", uninterrupted)
    net, state = _load_final(uninterrupted, _sft_model())

    start = build_model(ScratchConfig(**_sft_model()))
    load_checkpoint(pretrained, model=start)
    assert isinstance(start, Scratch)
    start.init_new_token_rows_(50257)
    val = SFTDataset.from_memmap(tmp_path / "sft-data" / "val.bin", tmp_path / "sft-data" / "val_mask.bin", row_length=17, end_id=50256)
    expected = dataloader_loss(start, _as_eval_loader(DataLoader(val, batch_size=4), max_batches=2))
    assert state["history"]["eval_steps"][0] == 0
    assert state["history"]["val_loss"][0] == pytest.approx(expected, rel=1e-6)

    oldest = sorted(run_dir.glob("step_*.pt"))[0]
    main(["--config", str(_write_sft_config(tmp_path, "sft", init_from=tmp_path / "moved.pt", resume_from=oldest))])
    resumed, resumed_state = _load_final(run_dir / "final.pt", _sft_model())
    assert resumed_state["history"]["lr"] == state["history"]["lr"]
    for (name, a), (_, b) in zip(net.named_parameters(), resumed.named_parameters()):
        assert torch.equal(a, b), name


def _chess_model(**overrides: Any) -> dict[str, Any]:
    return {"architecture": "chess", "context_length": 67, "embedding_dim": 32, "n_heads": 4, "n_transformer_layers": 2,
            "ffn_dim": 64, "vocab_size": 139, "value_bins": 15, "attention_impl": "manual"} | overrides


def _write_board_data(data_dir: Path) -> None:
    rng = np.random.default_rng(0)
    for split, n in (("train", 120), ("val", 40)):
        write_board_split(data_dir, split, [(rng.integers(0, 139, (n, 67), dtype=np.uint8), rng.random(n, dtype=np.float32))])
    write_board_meta(data_dir, source="unit", train_positions=120, val_positions=40)


_BOARD_META = {"format": "board-value", "dtype": "uint8", "value_dtype": "float32", "board_tokens": 67, "board_vocab": 139}


def test_check_data_needs_the_board_encoding() -> None:
    _check_data(ChessConfig(**_chess_model()), _BOARD_META)
    with pytest.raises(ValueError, match=r"model\.vocab_size=140, meta\.board_vocab=139"):
        _check_data(ChessConfig(**_chess_model(vocab_size=140)), _BOARD_META)
    with pytest.raises(ValueError, match=r"model\.context_length=66, meta\.board_tokens=67"):
        _check_data(ChessConfig(**_chess_model(context_length=66)), _BOARD_META)
    with pytest.raises(ValueError, match="meta.json value_dtype must be 'float32', received: float64"):
        _check_data(ChessConfig(**_chess_model()), _BOARD_META | {"value_dtype": "float64"})


def test_board_data_and_a_chess_model_go_only_together(tiny_model_cfg) -> None:
    for model, meta in ((ChessConfig(**_chess_model()), {"vocab_size": 50257}), (ChessConfig(**_chess_model()), _SFT_META),
                        (ScratchConfig(**_scratch_model()), _BOARD_META), (tiny_model_cfg, _BOARD_META)):
        received = f"received: {type(model).__name__} with meta.json format '{meta.get('format', 'tokens')}'"
        with pytest.raises(ValueError, match=f"board-value data and a chess model must be together, {received}"):
            _check_data(model, meta)


def test_load_meta_reads_boards_as_uint8(tmp_path: Path) -> None:
    _write_board_data(tmp_path)
    assert _load_meta(tmp_path)["dtype"] == "uint8"
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(json.loads(meta_path.read_text()) | {"dtype": "uint16"}))
    with pytest.raises(ValueError, match="meta.json dtype must be 'uint8', received: uint16"):
        _load_meta(tmp_path)


def test_datasets_reads_the_two_board_splits(tmp_path: Path) -> None:
    _write_board_data(tmp_path / "data")
    cfg = load_config(_write_config(tmp_path, "chess", _chess_model()), RunConfig)
    train, val = _datasets(cfg, _load_meta(cfg.data_dir))
    assert isinstance(train, BoardDataset) and isinstance(val, BoardDataset) and (len(train), len(val)) == (120, 40)


def test_chess_config_rejects_a_text_dataset(tmp_path: Path) -> None:
    docs = [f"Sample text number {i}, repeated words " * 8 for i in range(40)]
    write_splits(docs, tmp_path / "data", val_tokens=400, num_workers=2, source="unit", shards=[])
    with pytest.raises(ValueError, match="board-value data and a chess model must be together, received: ChessConfig with meta.json format 'tokens'"):
        main(["--config", str(_write_config(tmp_path, "wrong", _chess_model()))])


def test_chess_end_to_end_with_resume(tmp_path: Path) -> None:
    _write_board_data(tmp_path / "data")
    model = _chess_model()
    main(["--config", str(_write_config(tmp_path, "chess", model, grad_accum_steps=2))])
    run_dir = tmp_path / "ckpt" / "chess"
    steps = sorted(run_dir.glob("step_*.pt"))
    assert [p.name for p in steps] == ["step_000006.pt", "step_000012.pt"]
    uninterrupted = tmp_path / "chess_uninterrupted.pt"
    shutil.copy(run_dir / "final.pt", uninterrupted)

    main(["--config", str(_write_config(tmp_path, "chess", model, resume_from=steps[0], grad_accum_steps=2))])
    a, state_a = _load_final(uninterrupted, model)
    b, state_b = _load_final(run_dir / "final.pt", model)
    assert type(a) is ChessNet and state_a["global_step"] == state_b["global_step"] == 15
    assert state_a["history"]["val_loss"][0] == pytest.approx(math.log(15), abs=1e-6)
    assert state_a["history"]["lr"] == state_b["history"]["lr"]
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), name


def test_check_data_accepts_values_and_outcomes_as_board_labels() -> None:
    for meta in (_BOARD_META, _BOARD_META | {"labels": "values"}, _BOARD_META | {"labels": "outcomes"}):
        _check_data(ChessConfig(**_chess_model()), meta)
    with pytest.raises(ValueError, match="meta.json labels must be 'values' or 'outcomes', received: bins"):
        _check_data(ChessConfig(**_chess_model()), _BOARD_META | {"labels": "bins"})


def test_a_chess_run_trains_on_outcome_labels(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for split, n in (("train", 120), ("val", 40)):
        outcomes = 0.5 * result_outcomes(rng.choice([0.0, 0.5, 1.0], n)) + 0.5 * rng.dirichlet(np.ones(3), n)
        write_board_split(tmp_path / "data", split, [(rng.integers(0, 139, (n, 67), dtype=np.uint8), outcomes)], labels="outcomes")
    write_board_meta(tmp_path / "data", source="unit", train_positions=120, val_positions=40, labels="outcomes")
    main(["--config", str(_write_config(tmp_path, "chess", _chess_model()))])
    history = torch.load(tmp_path / "ckpt" / "chess" / "final.pt")["history"]
    assert history["val_loss"][0] == pytest.approx(math.log(15), abs=1e-4) and history["val_loss"][-1] < history["val_loss"][0]
