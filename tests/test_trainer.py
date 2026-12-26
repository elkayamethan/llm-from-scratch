import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim import AdamW
from torch.utils.data import Dataset

from architecture.models import GPT, ChessNet
from common.checkpoint import load_checkpoint, save_checkpoint
from common.config.schemas import ChessConfig, GPTConfig, RunConfig, TrainingConfig
from data import IGNORE_INDEX, PretrainingDataset, SFTDataset
from data.board import BoardDataset, result_outcomes
from data.loader import create_dataloaders
from training import param_groups, train
from training.loss import batch_loss
from training.trainer import _as_eval_loader, _eval_indices
from _ddp_helpers import sft_dataset  # pyright: ignore[reportMissingImports]


class _Recording(Dataset):
    """Records every index read so two runs' consumption can be compared"""

    def __init__(self, inner: Dataset) -> None:
        self.inner = inner
        self.seen: list[int] = []

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.seen.append(index)
        return self.inner[index]

    def __len__(self) -> int:
        return len(self.inner) # type: ignore


class _Stop(Exception):
    pass


def _loaders(cfg: TrainingConfig, *, masked: bool = False) -> tuple:
    """Pretraining windows, or as many SFT rows of 17 tokens with a random loss mask"""
    g = torch.Generator().manual_seed(0)
    if masked:
        train_ds, val_ds = _Recording(sft_dataset(124, g)), sft_dataset(31, g)
    else:
        train_ds = _Recording(PretrainingDataset(torch.randint(0, 64, (2000,), generator=g), context_size=16, stride=16))
        val_ds = PretrainingDataset(torch.randint(0, 64, (500,), generator=g), context_size=16, stride=16)
    return train_ds, create_dataloaders(train_ds, val_ds, batch_size=cfg.batch_size, seed=5) # type: ignore


def _model_and_opt(mcfg: GPTConfig, tcfg: TrainingConfig) -> tuple[GPT, AdamW]:
    torch.manual_seed(1)
    model = GPT(mcfg)
    opt = AdamW(param_groups(model, tcfg.weight_decay), lr=tcfg.max_lr, betas=tcfg.betas, eps=tcfg.eps)
    return model, opt


def test_history_shape(tiny_model_cfg, tiny_train_cfg) -> None:
    _, (tl, vl) = _loaders(tiny_train_cfg)
    model, opt = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    h = train(model, tl, vl, opt, tiny_train_cfg)
    assert len(h["lr"]) == len(h["grad_norm"]) == 30
    assert h["eval_steps"] == [0, 10, 20, 30]
    assert h["log_steps"] == [4, 8, 12, 16, 20, 24, 28, 30]
    assert len(h["step_loss"]) == len(h["tokens_per_sec"]) == 8
    assert all(v > 0 for v in h["tokens_per_sec"])
    assert all(0 < v < 10 for v in h["step_loss"])


def test_on_log_reports_window_mean_grad_norm(tiny_model_cfg, tiny_train_cfg) -> None:
    _, (tl, vl) = _loaders(tiny_train_cfg)
    model, opt = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    logged: list[tuple[int, float]] = []
    h = train(model, tl, vl, opt, tiny_train_cfg,
              on_log=lambda step, step_loss, tokens_per_sec, grad_norm: logged.append((step, grad_norm)))
    assert [step for step, _ in logged] == h["log_steps"]
    previous = 0
    for step, grad_norm in logged:
        window = h["grad_norm"][previous:step]
        assert grad_norm == pytest.approx(sum(window) / len(window))
        previous = step


@pytest.mark.parametrize("masked", [False, True])
def test_resume_is_exact(tmp_path: Path, tiny_model_cfg, tiny_train_cfg, masked: bool) -> None:
    ds_a, (tl_a, vl_a) = _loaders(tiny_train_cfg, masked=masked)
    model_a, opt_a = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    h_a = train(model_a, tl_a, vl_a, opt_a, tiny_train_cfg)

    ckpt = tmp_path / "step_000020.pt"
    ds_b, (tl_b, vl_b) = _loaders(tiny_train_cfg, masked=masked)
    model_b, opt_b = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    run_cfg = RunConfig(run_name="t", seed=5, data_dir=tmp_path, checkpoint_dir=tmp_path,
                        model=tiny_model_cfg, training=tiny_train_cfg)

    def save_and_crash(step: int, epoch: int, history: dict) -> None:
        save_checkpoint(ckpt, model=model_b, optimizer=opt_b, global_step=step, epoch=epoch,
                        run_cfg=run_cfg, history=history)
        raise _Stop

    with pytest.raises(_Stop):
        train(model_b, tl_b, vl_b, opt_b, tiny_train_cfg, on_checkpoint=save_and_crash)

    model_c, opt_c = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    state = load_checkpoint(ckpt, model=model_c, optimizer=opt_c)
    assert state["global_step"] == 20 and state["epoch"] == 1
    h_c = train(model_c, tl_b, vl_b, opt_c, tiny_train_cfg, start_step=20, history=state["history"])

    assert ds_b.seen == ds_a.seen
    for (name, a), (_, c) in zip(model_a.named_parameters(), model_c.named_parameters()):
        assert torch.equal(a, c), name
    for key in ("eval_steps", "train_loss", "val_loss", "lr", "grad_norm", "log_steps", "step_loss"):
        assert h_c[key] == h_a[key], key


def test_start_step_requires_matching_history(tiny_model_cfg, tiny_train_cfg) -> None:
    _, (tl, vl) = _loaders(tiny_train_cfg)
    model, opt = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    with pytest.raises(ValueError, match="history"):
        train(model, tl, vl, opt, tiny_train_cfg, start_step=3)
    bad = {k: [] for k in ("eval_steps", "train_loss", "val_loss", "lr", "grad_norm", "log_steps", "step_loss", "tokens_per_sec")}
    with pytest.raises(ValueError, match="start_step"):
        train(model, tl, vl, opt, tiny_train_cfg, start_step=3, history=bad)
    with pytest.raises(ValueError, match="start_step"):
        train(model, tl, vl, opt, tiny_train_cfg, start_step=30)


def test_requires_resumable_sampler(tiny_model_cfg, tiny_train_cfg) -> None:
    from torch.utils.data import DataLoader
    ds, (tl, vl) = _loaders(tiny_train_cfg)
    model, opt = _model_and_opt(tiny_model_cfg, tiny_train_cfg)
    with pytest.raises(ValueError, match="ResumableSampler"):
        train(model, DataLoader(ds, batch_size=4, shuffle=True), vl, opt, tiny_train_cfg)


def test_grad_accum_matches_large_batch(tiny_model_cfg) -> None:
    torch.manual_seed(0)
    model = GPT(tiny_model_cfg)
    x = torch.randint(0, 64, (8, 16))
    y = torch.randint(0, 64, (8, 16))
    batch_loss(model, x, y).backward()
    reference = [p.grad.clone() for p in model.parameters()] # type: ignore
    model.zero_grad()
    for xs, ys in zip(x.split(2), y.split(2)):
        (batch_loss(model, xs, ys) / 4).backward()
    for r, p in zip(reference, model.parameters()):
        assert torch.allclose(r, p.grad, atol=1e-6) # type: ignore


def test_eval_indices_shard_the_fixed_subset() -> None:
    shards = [_eval_indices(100, max_batches=3, batch_size=4, rank=r, world_size=2) for r in range(2)]
    assert list(shards[0]) == [0, 2, 4, 6, 8, 10] and list(shards[1]) == [1, 3, 5, 7, 9, 11]


def test_eval_indices_stop_at_the_dataset() -> None:
    assert list(_eval_indices(5, max_batches=3, batch_size=4, rank=0, world_size=1)) == [0, 1, 2, 3, 4]


def test_eval_indices_need_a_window_per_rank() -> None:
    with pytest.raises(ValueError, match="at least one window per rank"):
        _eval_indices(3, max_batches=1, batch_size=4, rank=0, world_size=4)


def test_single_process_eval_loader_is_the_first_batches() -> None:
    _, (_, vl) = _loaders(TrainingConfig(
        n_epochs=1, batch_size=4, max_lr=1e-3, min_lr=1e-4, warmup_steps=0, weight_decay=0.0,
        eval_freq=1, eval_batches=1, checkpoint_freq=1, log_freq=1,
    ))
    eval_loader = _as_eval_loader(vl, max_batches=2)
    expected = [x for x, _ in vl][:2]
    got = [x for x, _ in eval_loader]
    assert len(got) == 2 and all(torch.equal(a, b) for a, b in zip(got, expected))


def test_a_step_is_the_mean_over_every_supervised_target_of_its_micro_batches(tiny_model_cfg) -> None:
    supervised_per_row = [1, 2, 8, 15]
    tokens = torch.randint(0, 63, (4, 17), generator=torch.Generator().manual_seed(0))
    tokens[:, -1] = 63
    mask = torch.zeros(4, 17, dtype=torch.uint8)
    for row, count in enumerate(supervised_per_row):
        mask[row, 16 - count:16] = 1
    ds = SFTDataset(tokens.flatten(), mask.flatten(), row_length=17, end_id=63)
    cfg = TrainingConfig(
        n_epochs=1, batch_size=1, grad_accum_steps=4, max_lr=0.1, min_lr=0.1, warmup_steps=0, weight_decay=0.0,
        grad_clip_norm=None, use_bf16=False, eval_freq=1, eval_batches=1, checkpoint_freq=1, log_freq=1,
    )
    train_loader, val_loader = create_dataloaders(ds, ds, batch_size=1, seed=5)
    torch.manual_seed(1)
    model = GPT(tiny_model_cfg)
    reference = GPT(tiny_model_cfg)
    reference.load_state_dict(model.state_dict())

    history = train(model, train_loader, val_loader, torch.optim.SGD(model.parameters(), lr=0.1), cfg)

    rows = [ds[i] for i in range(4)]
    x, y = torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])
    assert sorted(int((r[1] != IGNORE_INDEX).sum()) for r in rows) == supervised_per_row
    token_mean = batch_loss(reference, x, y)
    token_mean.backward()
    with torch.no_grad():
        expected = {name: p - 0.1 * p.grad for name, p in reference.named_parameters()} # type: ignore
    reference.zero_grad()
    sum(batch_loss(reference, xi[None], yi[None]) for xi, yi in zip(x, y)).backward() # type: ignore
    with torch.no_grad():
        mean_of_means = {name: p - 0.1 * p.grad / 4 for name, p in reference.named_parameters()} # type: ignore

    assert history["step_loss"] == [pytest.approx(token_mean.item(), rel=1e-6)]
    for name, p in model.named_parameters():
        assert torch.allclose(p, expected[name], atol=1e-6), name
    assert not all(torch.allclose(p, mean_of_means[name], atol=1e-6) for name, p in model.named_parameters())


def test_one_hot_outcomes_train_exactly_like_result_bins(tiny_train_cfg: TrainingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    boards = torch.from_numpy(rng.integers(0, 139, (64, 67), dtype=np.uint8)).flatten()
    results = rng.choice([0.0, 0.5, 1.0], 64).astype(np.float32)
    datasets = [BoardDataset(boards, torch.from_numpy(results), bins=15),
                BoardDataset(boards, torch.from_numpy(result_outcomes(results)).flatten(), bins=15, labels="outcomes")]
    histories = []
    for dataset in datasets:
        ticks = itertools.count()
        monkeypatch.setattr("training.trainer.time.perf_counter", lambda: float(next(ticks)))
        torch.manual_seed(1)
        model = ChessNet(ChessConfig(architecture="chess", context_length=67, embedding_dim=32, n_heads=4, n_transformer_layers=2,
                                     ffn_dim=64, vocab_size=139, value_bins=15, attention_impl="manual"))
        loaders = create_dataloaders(dataset, dataset, batch_size=4, seed=5)
        histories.append(train(model, *loaders, AdamW(param_groups(model, 0.1), lr=1e-3), tiny_train_cfg))
    ids, outcomes = histories
    assert ids["tokens_per_sec"] == outcomes["tokens_per_sec"] and ids["tokens_per_sec"][0] == 4 * 2 * 4
    for key in ("train_loss", "val_loss", "step_loss", "grad_norm"):
        assert outcomes[key] == pytest.approx(ids[key], rel=1e-5), key
