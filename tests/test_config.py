from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from architecture.models import build_model
from common.config import load_config
from common.config.schemas import CONFIG_REGISTRY, ChessConfig, ChessTransformerConfig, ScratchConfig, GPTConfig, RunConfig, TrainingConfig, config_class
from common.paths import CONFIGS_DIR


def _training_kwargs() -> dict:
    return dict(
        n_epochs=1, batch_size=16, max_lr=3e-4, min_lr=3e-5, warmup_steps=10,
        weight_decay=0.1, eval_freq=5, eval_batches=2, checkpoint_freq=10, log_freq=2,
    )


def test_training_defaults() -> None:
    cfg = TrainingConfig(**_training_kwargs())
    assert cfg.betas == (0.9, 0.95) and cfg.eps == 1e-8 and cfg.grad_accum_steps == 1


@pytest.mark.parametrize("betas", [(0.9, 1.0), (-0.1, 0.95)])
def test_betas_validated(betas: tuple[float, float]) -> None:
    with pytest.raises(ValidationError):
        TrainingConfig(**_training_kwargs(), betas=betas)


@pytest.mark.parametrize("checkpoint_freq, log_freq", [(10, 3), (5, 10)])
def test_checkpoint_freq_must_be_multiple_of_log_freq(checkpoint_freq: int, log_freq: int) -> None:
    with pytest.raises(ValidationError, match="log_freq"):
        TrainingConfig(**{**_training_kwargs(), "checkpoint_freq": checkpoint_freq, "log_freq": log_freq})


def test_training_model_validate_returns_instance() -> None:
    cfg = TrainingConfig.model_validate(_training_kwargs())
    assert isinstance(cfg, TrainingConfig)
    assert cfg.checkpoint_freq % cfg.log_freq == 0


def test_run_config_from_yaml(tmp_path: Path, tiny_model_cfg) -> None:
    doc = {
        "run_name": "smoke", "seed": 1, "data_dir": "datasets/smoke", "checkpoint_dir": "checkpoints",
        "model": tiny_model_cfg.model_dump(), "training": {**_training_kwargs(), "betas": [0.9, 0.95]},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(doc))
    cfg = load_config(path, RunConfig)
    assert cfg.model == tiny_model_cfg
    assert cfg.training.betas == (0.9, 0.95)
    assert isinstance(cfg.data_dir, Path) and cfg.resume_from is None and cfg.device is None
    assert cfg.num_workers == 0 and cfg.pin_memory is False and cfg.keep_last == 3


def test_run_config_rejects_unknown_key(tiny_model_cfg) -> None:
    with pytest.raises(ValidationError):
        RunConfig(run_name="x", seed=1, data_dir="d", checkpoint_dir="c", model=tiny_model_cfg,
                  training=_training_kwargs(), tokenizer="gpt2") # pyright: ignore[reportCallIssue]


def test_registry_has_run_config() -> None:
    assert config_class("RunConfig") is RunConfig


def test_world_size_defaults_to_one_and_is_positive() -> None:
    assert TrainingConfig(**_training_kwargs()).world_size == 1
    assert TrainingConfig(**_training_kwargs(), world_size=8).world_size == 8
    with pytest.raises(ValidationError):
        TrainingConfig(**_training_kwargs(), world_size=0)


def _scratch_kwargs(**overrides) -> dict:
    return dict(
        architecture="scratch", context_length=64, embedding_dim=64, n_heads=4, n_kv_heads=2,
        n_transformer_layers=2, ffn_dim=96, vocab_size=128, tokenizer_vocab_size=120, attention_impl="manual",
    ) | overrides


def _run_doc(model: dict) -> dict:
    return {"run_name": "t", "seed": 1, "data_dir": "d", "checkpoint_dir": "c", "model": model, "training": _training_kwargs()}


def test_scratch_defaults_and_head_dim() -> None:
    cfg = ScratchConfig(**_scratch_kwargs())
    assert cfg.rope_theta == 10000.0 and cfg.norm_eps == 1e-6 and cfg.head_dim == 16 and cfg.document_end_id is None


@pytest.mark.parametrize("overrides, message", [
    ({"embedding_dim": 70}, "embedding_dim must be divisible by n_heads"),
    ({"n_kv_heads": 3}, "n_heads must be divisible by n_kv_heads"),
    ({"embedding_dim": 36}, "head_dim must be even"),
    ({"attention_impl": "sdpa", "embedding_dim": 48}, "multiple of 8"),
    ({"tokenizer_vocab_size": 129}, "tokenizer_vocab_size must be <= vocab_size"),
    ({"document_end_id": 120}, "document_end_id must be < tokenizer_vocab_size, received: document_end_id=120, tokenizer_vocab_size=120"),
    ({"document_end_id": -1}, "greater than or equal to 0"),
])
def test_scratch_validators(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ScratchConfig(**_scratch_kwargs(**overrides))


def test_run_config_selects_the_architecture(tiny_model_cfg) -> None:
    assert isinstance(RunConfig.model_validate(_run_doc(tiny_model_cfg.model_dump())).model, GPTConfig)
    assert isinstance(RunConfig.model_validate(_run_doc(_scratch_kwargs())).model, ScratchConfig)


def test_untagged_model_is_gpt2(tiny_model_cfg) -> None:
    legacy = tiny_model_cfg.model_dump(mode="json")
    del legacy["architecture"]
    cfg = RunConfig.model_validate(_run_doc(legacy))
    assert cfg.model == tiny_model_cfg and cfg.model.architecture == "gpt2"


def test_unknown_architecture_is_rejected() -> None:
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        RunConfig.model_validate(_run_doc(_scratch_kwargs(architecture="llama")))


def test_scratch_requires_its_tag() -> None:
    untagged = _scratch_kwargs()
    del untagged["architecture"]
    with pytest.raises(ValidationError):
        RunConfig.model_validate(_run_doc(untagged))


@pytest.mark.parametrize("name", ["smoke-mps.yaml", "gpt2-small-fineweb-edu-10bt.yaml", "gpt2-large-fineweb-edu-10bt.yaml"])
def test_existing_configs_still_load_as_gpt2(name: str) -> None:
    cfg = load_config(CONFIGS_DIR / name, RunConfig)
    assert isinstance(cfg.model, GPTConfig) and cfg.model.architecture == "gpt2"


def test_registry_has_scratch_config() -> None:
    assert config_class("ScratchConfig") is ScratchConfig


def test_registered_configs_are_frozen_and_forbid_extra_keys() -> None:
    for cls in CONFIG_REGISTRY.values():
        assert cls.model_config.get("extra") == "forbid" and cls.model_config.get("frozen"), cls.__name__


def test_scratch_780m_run_config() -> None:
    cfg = load_config(CONFIGS_DIR / "scratch-780m-fineweb-edu-30bt.yaml", RunConfig)
    assert isinstance(cfg.model, ScratchConfig)
    t = cfg.training
    assert t.world_size == 8
    assert t.batch_size * t.grad_accum_steps * t.world_size * cfg.model.context_length == 2**20
    assert (t.eval_batches * t.batch_size) % t.world_size == 0
    with torch.device("meta"):
        assert sum(p.numel() for p in build_model(cfg.model).parameters()) == 778_840_320


def test_run_config_init_from_defaults_to_none(tiny_model_cfg) -> None:
    doc = {"run_name": "t", "seed": 1, "data_dir": "d", "checkpoint_dir": "c", "model": tiny_model_cfg.model_dump(), "training": _training_kwargs()}
    assert RunConfig.model_validate(doc).init_from is None
    assert RunConfig.model_validate(doc | {"init_from": "checkpoints/x/final.pt"}).init_from == Path("checkpoints/x/final.pt")


@pytest.mark.parametrize("sft, pretrained", [
    ("scratch-780m-sft-tulutalk.yaml", "scratch-780m-fineweb-edu-30bt.yaml"),
    ("scratch-sft-smoke-mps.yaml", "scratch-smoke-mps.yaml"),
])
def test_sft_configs_start_from_their_pretraining_run(sft: str, pretrained: str) -> None:
    from cli.train import _check_initializable

    sft_cfg, pretrained_cfg = load_config(CONFIGS_DIR / sft, RunConfig), load_config(CONFIGS_DIR / pretrained, RunConfig)
    assert isinstance(sft_cfg.model, ScratchConfig) and sft_cfg.model.document_end_id == 50256
    assert sft_cfg.model.tokenizer_vocab_size == 50259 and sft_cfg.training.weight_decay == 0.0
    assert sft_cfg.init_from == pretrained_cfg.checkpoint_dir / pretrained_cfg.run_name / "final.pt"
    state = {"run_cfg_class": "RunConfig", "run_cfg": pretrained_cfg.model_dump(mode="json")}
    assert _check_initializable(state, sft_cfg) == pretrained_cfg.model


def test_scratch_780m_sft_config() -> None:
    cfg = load_config(CONFIGS_DIR / "scratch-780m-sft-tulutalk.yaml", RunConfig)
    t = cfg.training
    assert t.n_epochs == 3 and t.world_size == 8
    assert t.batch_size * t.grad_accum_steps * t.world_size * cfg.model.context_length == 2**17
    assert (t.eval_batches * t.batch_size) % (t.world_size * t.batch_size) == 0 and t.eval_batches * t.batch_size <= 955


def test_registry_has_chess_configs() -> None:
    assert config_class("ChessConfig") is ChessConfig and config_class("ChessTransformerConfig") is ChessTransformerConfig


@pytest.mark.parametrize("name", ["chess-smoke-mps.yaml", "chess-10m-lichess.yaml"])
def test_chess_configs_load(name: str) -> None:
    cfg = load_config(CONFIGS_DIR / name, RunConfig)
    assert isinstance(cfg.model, ChessConfig) and cfg.model.context_length == 67 and cfg.model.vocab_size == 139


def test_chess_10m_run_config() -> None:
    cfg = load_config(CONFIGS_DIR / "chess-10m-lichess.yaml", RunConfig)
    t = cfg.training
    assert t.world_size * t.batch_size * t.grad_accum_steps == 8192
    assert (t.eval_batches * t.batch_size) % t.world_size == 0
    with torch.device("meta"):
        assert sum(p.numel() for p in build_model(cfg.model).parameters()) == 10_336_256


def test_the_lookahead_run_fine_tunes_the_lichess_model() -> None:
    stage_1 = load_config(CONFIGS_DIR / "chess-10m-lichess.yaml", RunConfig)
    cfg = load_config(CONFIGS_DIR / "chess-10m-lichess-lookahead.yaml", RunConfig)
    assert cfg.init_from == stage_1.checkpoint_dir / stage_1.run_name / "final.pt" and cfg.model == stage_1.model
    assert cfg.run_name != stage_1.run_name and cfg.data_dir != stage_1.data_dir
    t = cfg.training
    assert t.batch_size * t.grad_accum_steps * t.world_size == 8192 and (t.n_epochs, t.max_lr, t.min_lr) == (1, 3e-4, 3e-5)
