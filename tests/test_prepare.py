import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from cli.prepare_fineweb_edu import _parse_args, _shard_order, write_splits
from common.paths import DATASETS_DIR
from data.tokenizer import GPT2Tokenizer


def _docs() -> list[str]:
    return [f"Document number {i}. " + "word " * (i % 7 + 1) for i in range(40)]


def test_write_splits(tmp_path: Path) -> None:
    meta = write_splits(_docs(), tmp_path, val_tokens=50, num_workers=2, source="unit", shards=["a", "b"])

    tok = GPT2Tokenizer()
    expected = [np.asarray(tok.encode(d) + [tok.eot_id], dtype=np.uint16) for d in _docs()]
    val = np.fromfile(tmp_path / "val.bin", dtype=np.uint16)
    train = np.fromfile(tmp_path / "train.bin", dtype=np.uint16)

    n_val = meta["val_docs"]
    assert np.array_equal(val, np.concatenate(expected[:n_val]))
    assert np.array_equal(train, np.concatenate(expected[n_val:]))
    assert len(val) >= 50 and len(np.concatenate(expected[: n_val - 1])) < 50
    assert val[-1] == tok.eot_id and train[-1] == tok.eot_id

    on_disk = json.loads((tmp_path / "meta.json").read_text())
    assert on_disk == meta
    assert meta["train_tokens"] == len(train) and meta["val_tokens"] == len(val)
    assert meta["train_docs"] + meta["val_docs"] == 40
    assert meta["tokenizer"] == "gpt2" and meta["vocab_size"] == 50257 and meta["eot_id"] == 50256
    assert meta["dtype"] == "uint16" and meta["source"] == "unit" and meta["shards"] == ["a", "b"]


def _expected() -> list[np.ndarray]:
    tok = GPT2Tokenizer()
    return [np.asarray(tok.encode(d) + [tok.eot_id], dtype=np.uint16) for d in _docs()]


def test_write_splits_stops_at_the_train_budget_on_a_document_boundary(tmp_path: Path) -> None:
    meta = write_splits(_docs(), tmp_path, val_tokens=50, num_workers=2, source="unit", shards=["a"], max_train_tokens=60)
    expected = _expected()
    n_val, n_train = meta["val_docs"], meta["train_docs"]
    train = np.fromfile(tmp_path / "train.bin", dtype=np.uint16)
    assert np.array_equal(train, np.concatenate(expected[n_val:n_val + n_train]))
    assert len(train) >= 60 and len(np.concatenate(expected[n_val:n_val + n_train - 1])) < 60
    assert meta["max_train_tokens"] == 60 and meta["train_tokens"] == len(train) and n_val + n_train < 40


def test_a_budget_larger_than_the_corpus_keeps_everything(tmp_path: Path) -> None:
    meta = write_splits(_docs(), tmp_path, val_tokens=50, num_workers=2, source="unit", shards=["a"], max_train_tokens=10**9)
    assert meta["train_docs"] + meta["val_docs"] == 40 and meta["max_train_tokens"] == 10**9


def test_no_budget_is_recorded_as_null(tmp_path: Path) -> None:
    meta = write_splits(_docs(), tmp_path, val_tokens=50, num_workers=2, source="unit", shards=["a"])
    assert meta["max_train_tokens"] is None


def test_shards_are_read_once_the_documents_are_consumed(tmp_path: Path) -> None:
    consumed: list[str] = []

    def docs() -> Iterator[str]:
        for shard in ("s0", "s1"):
            consumed.append(shard)
            yield from _docs()[:20]

    meta = write_splits(docs(), tmp_path, val_tokens=50, num_workers=2, source="unit", shards=consumed)
    assert meta["shards"] == ["s0", "s1"]


def test_shard_order_round_robins_the_groups() -> None:
    names = ["001_00001.parquet", "000_00000.parquet", "001_00000.parquet", "000_00001.parquet", "002_00000.parquet"]
    assert _shard_order(names) == ["000_00000.parquet", "001_00000.parquet", "002_00000.parquet", "000_00001.parquet", "001_00001.parquet"]


def test_shard_order_keeps_the_10bt_order() -> None:
    names = [f"{group:03d}_00000.parquet" for group in range(14)]
    assert _shard_order(list(reversed(names))) == names


def test_parse_args_defaults_follow_the_sample() -> None:
    args = _parse_args([])
    assert args.sample == "10BT" and args.max_train_tokens is None and args.out_dir == DATASETS_DIR / "fineweb-edu-10bt"
    args = _parse_args(["--sample", "100BT", "--max-train-tokens", "50000000000"])
    assert args.out_dir == DATASETS_DIR / "fineweb-edu-100bt" and args.max_train_tokens == 50_000_000_000


@pytest.mark.parametrize("argv", [["--max-train-tokens", "0"], ["--sample", "1BT"]])
def test_parse_args_rejects_bad_values(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parse_args(argv)
