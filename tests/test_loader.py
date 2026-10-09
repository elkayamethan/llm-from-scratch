import torch

from data import IGNORE_INDEX, PretrainingDataset, ResumableSampler, SFTDataset
from data import create_dataloaders


def _datasets() -> tuple[PretrainingDataset, PretrainingDataset]:
    g = torch.Generator().manual_seed(0)
    train = PretrainingDataset(torch.randint(0, 64, (500,), generator=g), context_size=8, stride=8)
    val = PretrainingDataset(torch.randint(0, 64, (100,), generator=g), context_size=8, stride=8)
    return train, val


def test_loader_configuration() -> None:
    train_ds, val_ds = _datasets()
    train, val = create_dataloaders(train_ds, val_ds, batch_size=4, seed=7)
    assert isinstance(train.sampler, ResumableSampler)
    assert train.batch_size == 4 and val.batch_size == 4
    assert train.drop_last and not val.drop_last
    assert len(train) == len(train_ds) // 4


def test_val_loader_is_sequential() -> None:
    train_ds, val_ds = _datasets()
    _, val = create_dataloaders(train_ds, val_ds, batch_size=4, seed=7)
    x, _ = next(iter(val))
    assert torch.equal(x, torch.stack([val_ds[i][0] for i in range(4)]))


def test_train_batches_follow_sampler() -> None:
    train_ds, val_ds = _datasets()
    train, _ = create_dataloaders(train_ds, val_ds, batch_size=4, seed=7)
    sampler = train.sampler
    assert isinstance(sampler, ResumableSampler)
    sampler.set_epoch(0)
    order = list(train.sampler)
    it = iter(train)
    for b in range(2):
        x, _ = next(it)
        assert torch.equal(x, torch.stack([train_ds[i][0] for i in order[4 * b: 4 * b + 4]]))


def test_train_loader_is_rank_sharded() -> None:
    train_ds, val_ds = _datasets()
    loaders = [create_dataloaders(train_ds, val_ds, batch_size=4, seed=7, rank=r, world_size=2)[0] for r in range(2)]
    assert [len(loader) for loader in loaders] == [len(train_ds) // 2 // 4] * 2
    samplers = [loader.sampler for loader in loaders]
    assert all(isinstance(s, ResumableSampler) and s.world_size == 2 for s in samplers)
    for s in samplers:
        assert isinstance(s, ResumableSampler)
        s.set_epoch(0)
    first, second = (set(s) for s in samplers)
    assert not first & second


def test_sft_datasets_go_through_the_same_loaders() -> None:
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 50, (50, 9), generator=g)
    tokens[:, -1] = 99
    mask = torch.randint(0, 2, (50, 9), generator=g)
    mask[:, 0], mask[:, 7], mask[:, 8] = 0, 1, 0
    train_ds = SFTDataset(tokens[:40].flatten(), mask[:40].flatten(), row_length=9, end_id=99)
    val_ds = SFTDataset(tokens[40:].flatten(), mask[40:].flatten(), row_length=9, end_id=99)
    train, val = create_dataloaders(train_ds, val_ds, batch_size=4, seed=7)
    assert isinstance(train.sampler, ResumableSampler) and len(train) == 10 and len(val) == 3
    x, y = next(iter(val))
    assert x.shape == y.shape == (4, 8) and (y == IGNORE_INDEX).any()
