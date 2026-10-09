import pickle
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from data import IGNORE_INDEX, PretrainingDataset, SFTDataset
from data.packing import fit_conversations, pack_rows


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, np.ndarray]:
    arr = np.random.default_rng(0).integers(0, 50257, size=10_007, dtype=np.uint16)
    path = tmp_path / "train.bin"
    arr.tofile(path)
    return path, arr


def test_matches_in_memory(corpus: tuple[Path, np.ndarray]) -> None:
    path, arr = corpus
    mm = PretrainingDataset.from_memmap(path, context_size=32, stride=16, dtype=np.uint16)
    ref = PretrainingDataset(torch.from_numpy(arr.astype(np.int64)), context_size=32, stride=16)
    assert len(mm) == len(ref)
    for i in (0, 1, len(ref) // 2, len(ref) - 1):
        x, y = mm[i]
        rx, ry = ref[i]
        assert x.dtype == torch.int64 and y.dtype == torch.int64
        assert torch.equal(x, rx) and torch.equal(y, ry)


def test_pickle_excludes_array(corpus: tuple[Path, np.ndarray]) -> None:
    path, _ = corpus
    ds = PretrainingDataset.from_memmap(path, context_size=32, stride=16, dtype=np.uint16)
    ds[0]
    assert len(pickle.dumps(ds)) < 2_000


def test_workers(corpus: tuple[Path, np.ndarray]) -> None:
    path, arr = corpus
    ds = PretrainingDataset.from_memmap(path, context_size=32, stride=32, dtype=np.uint16)
    x, y = next(iter(DataLoader(ds, batch_size=4, num_workers=2)))
    flat = torch.from_numpy(arr[: 4 * 32 + 1].astype(np.int64))
    assert torch.equal(x, flat[:-1].view(4, 32))
    assert torch.equal(y, flat[1:].view(4, 32))


def test_rejects_partial_item(tmp_path: Path) -> None:
    path = tmp_path / "odd.bin"
    path.write_bytes(b"\x00" * 7)
    with pytest.raises(ValueError, match="multiple of"):
        PretrainingDataset.from_memmap(path, context_size=2, stride=1, dtype=np.uint16)


END = 99


def test_sft_row_is_its_conversations_closed_by_end_with_only_their_supervised_targets() -> None:
    tokens = torch.tensor([11, 12, 13, 14, END, 21, 22, END])
    mask = torch.tensor([0, 1, 1, 0, 0, 0, 1, 0], dtype=torch.uint8)
    ds = SFTDataset(tokens, mask, row_length=8, end_id=END)
    assert len(ds) == 1
    x, y = ds[0]
    assert x.dtype == y.dtype == torch.int64
    assert x.tolist() == [11, 12, 13, END, 21, 22, END]
    assert y.tolist() == [12, 13, IGNORE_INDEX, IGNORE_INDEX, 22, IGNORE_INDEX, IGNORE_INDEX]
    assert IGNORE_INDEX == -100


def _conversations(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n conversations of 1 to 30 tokens below END, each closed by END, with random supervision after the first token"""
    g = torch.Generator().manual_seed(seed)
    tokens: list[int] = []
    mask: list[int] = []
    for _ in range(n):
        length = int(torch.randint(1, 31, (1,), generator=g))
        tokens += torch.randint(0, END, (length,), generator=g).tolist() + [END]
        mask += [0] + torch.randint(0, 2, (length - 1,), generator=g).tolist() + [0]
    return torch.tensor(tokens), torch.tensor(mask, dtype=torch.uint8)


def _rows(ds: SFTDataset) -> list[list[int]]:
    """Every row in item order: x plus the last token, which is always END"""
    return [ds[i][0].tolist() + [END] for i in range(len(ds))]


def test_sft_rows_hold_every_kept_conversation_once() -> None:
    tokens, mask = _conversations(300, seed=0)
    ds = SFTDataset(tokens, mask, row_length=24, end_id=END)
    starts, lengths, truncated, dropped = fit_conversations(tokens.numpy(), mask.numpy(), row_length=24, end_id=END)
    expected = [(tokens[s:s + n].tolist() + [END], mask[s:s + n].tolist() + [0]) for s, n in zip(starts.tolist(), lengths.tolist())]

    found = []
    for i in range(len(ds)):
        x, y = ds[i]
        row, supervised = x.tolist() + [END], [0] + (y != IGNORE_INDEX).int().tolist()
        start = 0
        for end, token in enumerate(row):
            if token == END:
                if end > start:
                    found.append((row[start:end + 1], supervised[start:end + 1]))
                else:
                    assert supervised[end] == 0
                start = end + 1

    assert sorted(found) == sorted(expected)
    assert 0 < truncated and 0 < dropped
    assert (ds.conversations, ds.truncated, ds.dropped) == (len(starts), truncated, dropped)
    assert ds.fill == pytest.approx(sum(n + 1 for n in lengths.tolist()) / (len(ds) * 24))


def test_sft_rows_are_a_fixed_shuffle_of_the_best_fit_rows() -> None:
    tokens, mask = _conversations(300, seed=0)
    starts, lengths, _, _ = fit_conversations(tokens.numpy(), mask.numpy(), row_length=24, end_id=END)
    best_fit = []
    for row in pack_rows((lengths + 1).tolist(), 24):
        ids = [t for i in row for t in tokens[int(starts[i]):int(starts[i] + lengths[i])].tolist() + [END]]
        best_fit.append(ids + [END] * (24 - len(ids)))

    first = _rows(SFTDataset(tokens, mask, row_length=24, end_id=END))
    torch.manual_seed(123)
    second = _rows(SFTDataset(tokens, mask, row_length=24, end_id=END))
    assert first == second
    assert sorted(first) == sorted(best_fit) and first != best_fit


def test_sft_memmap_matches_in_memory_after_pickling(tmp_path: Path) -> None:
    """A spawned DataLoader worker receives the dataset exactly this way"""
    tokens, mask = _conversations(100, seed=1)
    tokens.numpy().astype(np.uint16).tofile(tmp_path / "train.bin")
    mask.numpy().tofile(tmp_path / "train_mask.bin")
    mm = pickle.loads(pickle.dumps(SFTDataset.from_memmap(tmp_path / "train.bin", tmp_path / "train_mask.bin", row_length=24, end_id=END)))
    ref = SFTDataset(tokens, mask, row_length=24, end_id=END)
    assert len(mm) == len(ref)
    for i in range(len(ref)):
        assert torch.equal(mm[i][0], ref[i][0]) and torch.equal(mm[i][1], ref[i][1])


@pytest.mark.parametrize("tokens, mask, row_length, message", [
    ([1, END], [0], 8, "token_ids and loss_mask must have the same length, received: 2 and 1"),
    ([1, 2, END], [0, 1, 0], 1, "row_length must be >= 2, received: 1"),
    ([1, 2], [0, 1], 8, "token_ids must end with end_id, received: last token=2, end_id=99"),
    ([], [], 8, "token_ids must end with end_id, received: last token=None, end_id=99"),
    ([1, 2, END, 3, END], [0, 1, 0, 1, 0], 8, "the first token of every conversation must be unsupervised, received: 1 supervised first tokens"),
    ([1, 2, 3, END], [0, 0, 1, 0], 3, "at least one conversation must fit in row_length, received: 0 of 1 conversations, row_length=3"),
])
def test_sft_rejects_bad_inputs(tokens: list[int], mask: list[int], row_length: int, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        SFTDataset(torch.tensor(tokens, dtype=torch.long), torch.tensor(mask, dtype=torch.uint8), row_length=row_length, end_id=END)
