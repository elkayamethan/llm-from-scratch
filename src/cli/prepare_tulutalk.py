import argparse
import json
import os
import hashlib
import numpy as np

from itertools import islice
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence
from huggingface_hub import HfApi, hf_hub_download
from pyarrow import parquet

from common.paths import DATASETS_DIR
from data.tokenizer import ChatMLTokenizer


REPO = "aladinDJ/tulutalk-annotated"
REVISION = "98540a7af34f178717eece3eee2e4ff3786c06cd"
Message = Mapping[str, str]


_tokenizer: ChatMLTokenizer | None = None
_val_per_mille: int | None = None

def _init_worker(val_per_mille: int) -> None:
    global _tokenizer, _val_per_mille
    
    _val_per_mille = val_per_mille
    _tokenizer = ChatMLTokenizer()

def encode_conversation(messages: Sequence[Message], tokenizer: ChatMLTokenizer) -> tuple[np.ndarray, np.ndarray]:
    """Returns (ids, supervised mask) with EOT to close the conversation (mask False)"""
    
    ids: list[int] = []
    mask: list[bool] = []
    for message in messages:
        message_ids, message_mask = tokenizer.encode_message(message["role"], message["content"])
        ids += message_ids
        mask += message_mask

    return np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16), np.asarray(mask + [False], dtype=np.uint8)

def is_val_prompt(messages: Sequence[Message], *, per_mille: int) -> bool:
    """sha256 of its first user message (first 8 bytes big-endian, mod 1000 < per_mille) determines if it goes to val"""
    
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    digest = hashlib.sha256(first_user.strip().encode("utf-8")).digest()
    
    return int.from_bytes(digest[:8], "big") % 1000 < per_mille

def _encode(messages: Sequence[Message]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Returns (ids, mask, is_val) for one conversation"""

    assert _tokenizer is not None, "Tokenizer must be initialized before tokenizing"
    assert _val_per_mille is not None, "_val_per_mille must be set before splitting"
    ids, mask = encode_conversation(messages, _tokenizer)

    return ids, mask, is_val_prompt(messages, per_mille=_val_per_mille)


def prepare(
    conversations: Iterable[Sequence[Message]],
    out_dir: Path,
    *,
    val_per_mille: int,
    num_workers: int,
    source: str,
    revision: str,
    shards: list[str],
    max_conversations: int | None = None,
) -> dict:
    """
    Encodes conversations in order with the 'ChatML' template, splits train/val by prompt hash (is_val_prompt), writes meta.json.
    Writes {train/val}.bin (uint16 ids) and {train/val}_mask.bin (uint8, 1 = supervised target).
    Returns: meta dict.
    
    Note: conversations are written whole, each closed by EOT.
    Note: 'shards' is read only after conversations is consumed.
    """

    if not (0 < val_per_mille < 1000):
        raise ValueError(f"0 < val_per_mille < 1000 must hold, received: {val_per_mille}")
    if num_workers <= 0:
        raise ValueError(f"num_workers must be > 0, received: {num_workers}")
    
    counts = {split: {"conversations": 0, "tokens": 0, "supervised_tokens": 0} for split in ("train", "val")}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)
    with (
        open(out_dir / "train.bin", "wb") as train_ids,
        open(out_dir / "train_mask.bin", "wb") as train_mask,
        open(out_dir / "val.bin", "wb") as val_ids,
        open(out_dir / "val_mask.bin", "wb") as val_mask,
        Pool(num_workers, initializer=_init_worker, initargs=(val_per_mille,)) as pool,
    ):
        files = {"train": (train_ids, train_mask), "val": (val_ids, val_mask)}
        for ids, mask, is_val in pool.imap(_encode, conversations, chunksize=64):
            split = "val" if is_val else "train"
            ids_file, mask_file = files[split]
            
            ids_file.write(ids.tobytes())
            mask_file.write(mask.tobytes())
            
            counts[split]["conversations"] += 1
            counts[split]["tokens"] += len(ids)
            counts[split]["supervised_tokens"] += int(mask.sum())

    read = counts["train"]["conversations"] + counts["val"]["conversations"]
    for split in ("train", "val"):
        if counts[split]["conversations"] == 0:
            raise ValueError(f"every split must hold at least one conversation, received: 0 {split} conversations out of {read} read")

    tokenizer = ChatMLTokenizer()
    meta = {
        "format": "sft",
        "source": source,
        "revision": revision,
        "shards": list(shards),
        "template": "chatml",
        "special_tokens": {"<|im_start|>": tokenizer.im_start_id, "<|im_end|>": tokenizer.im_end_id},
        "vocab_size": tokenizer.vocab_size,
        "eot_id": tokenizer.eot_id,
        "dtype": "uint16",
        "mask_dtype": "uint8",
        "val_per_mille": val_per_mille,
        "split_key": "sha256 of the stripped first user message, first 8 bytes big-endian, mod 1000",
        "max_conversations": max_conversations,
        "conversations_read": read,
        **counts,
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def _list_shards(revision: str) -> list[str]:
    """Returns the sorted repository paths of the dataset's parquet shards"""
    
    repo_files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=revision)
    return sorted([f for f in repo_files if f.startswith("data/") and f.endswith(".parquet")])


def _iter_conversations(repo_paths: list[str], *, revision: str, cache_dir: Path | None, consumed: list[str]) -> Iterator[list[dict[str, str]]]:
    """Downloads each shard only when the reader reaches it, appends its name to consumed, and yields its conversations"""

    for repo_path in repo_paths:
        path = hf_hub_download(REPO, repo_path, repo_type="dataset", revision=revision, cache_dir=cache_dir)
        consumed.append(Path(repo_path).name)
        for batch in parquet.ParquetFile(path).iter_batches(columns=["messages"], batch_size=1024):
            yield from batch.column("messages").to_pylist()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize TuluTalk with the ChatML template into uint16 conversation streams plus a loss mask.")
    parser.add_argument("--out-dir", type=Path, default=DATASETS_DIR / "tulutalk-chatml", help="output directory, default is datasets/tulutalk-chatml")
    parser.add_argument("--val-per-mille", type=int, default=5, help="share of prompts routed to val, in conversations per thousand")
    parser.add_argument("--max-conversations", type=int, default=None, help="stop after this many conversations (smoke runs)")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(), help="tokenizer worker processes")
    parser.add_argument("--revision", default=REVISION, help="dataset commit to read")
    parser.add_argument("--cache-dir", type=Path, default=None, help="huggingface_hub cache directory, default is the hub's own")
    args = parser.parse_args(argv)

    if not 0 < args.val_per_mille < 1000:
        parser.error(f"--val-per-mille must be in [1, 999], received: {args.val_per_mille}")
    if args.max_conversations is not None and args.max_conversations <= 0:
        parser.error(f"--max-conversations must be > 0, received: {args.max_conversations}")
    if args.num_workers is None or args.num_workers <= 0:
        parser.error(f"--num-workers must be > 0, received: {args.num_workers}")

    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    consumed: list[str] = []
    conversations = _iter_conversations(_list_shards(args.revision), revision=args.revision, cache_dir=args.cache_dir, consumed=consumed)
    if args.max_conversations is not None:
        conversations = islice(conversations, args.max_conversations)

    meta = prepare(
        conversations,
        args.out_dir,
        val_per_mille=args.val_per_mille,
        num_workers=args.num_workers,
        source=REPO,
        revision=args.revision,
        shards=consumed,
        max_conversations=args.max_conversations,
    )

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
