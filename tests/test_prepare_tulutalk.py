import json
from pathlib import Path

import numpy as np
import pytest

from cli.prepare_tulutalk import REVISION, _parse_args, encode_conversation, is_val_prompt, prepare
from common.paths import DATASETS_DIR
from data.tokenizer import ChatMLTokenizer

TOK = ChatMLTokenizer()


def _msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def _encoded(messages: list[dict[str, str]]) -> list[tuple[list[int], list[bool]]]:
    return [TOK.encode_message(m["role"], m["content"]) for m in messages]


def test_a_conversation_is_all_of_its_messages_then_eot() -> None:
    messages = [_msg("system", "Be brief."), _msg("user", "Hi"), _msg("assistant", "Hello!"), _msg("user", "Thanks " * 300)]
    ids, mask = encode_conversation(messages, TOK)
    assert ids.dtype == np.uint16 and mask.dtype == np.uint8
    assert ids.tolist() == [t for message_ids, _ in _encoded(messages) for t in message_ids] + [50256]
    assert mask.tolist() == [int(f) for _, flags in _encoded(messages) for f in flags] + [0]


def test_val_split_depends_only_on_the_stripped_first_user_message() -> None:
    a = [_msg("system", "S"), _msg("user", "  What is 2+2?\n"), _msg("assistant", "4")]
    b = [_msg("user", "What is 2+2?"), _msg("assistant", "Four."), _msg("user", "Sure?"), _msg("assistant", "Yes.")]
    for per_mille in (1, 5, 500, 937, 938, 999):
        assert is_val_prompt(a, per_mille=per_mille) == is_val_prompt(b, per_mille=per_mille)


def test_val_split_is_the_sha256_prefix_mod_1000() -> None:
    # sha256(b"What is 2+2?"), first 8 bytes big-endian, mod 1000 == 937
    messages = [_msg("user", "What is 2+2?"), _msg("assistant", "4")]
    assert not is_val_prompt(messages, per_mille=937) and is_val_prompt(messages, per_mille=938)


def test_val_share_is_close_to_per_mille() -> None:
    prompts = [[_msg("user", f"prompt {i}"), _msg("assistant", "x")] for i in range(20_000)]
    share = sum(is_val_prompt(p, per_mille=50) for p in prompts) / len(prompts)
    assert abs(share - 0.05) < 0.006


def _conversations() -> list[list[dict[str, str]]]:
    conversations = []
    for i in range(400):
        kind = i % 4
        if kind == 0:
            conversations.append([_msg("user", f"Question {i}?"), _msg("assistant", "Answer " * (i % 9 + 1))])
        elif kind == 1:
            conversations.append([_msg("system", "Be terse."), _msg("user", f"Task {i}"), _msg("assistant", "Done " * (i % 5 + 1))])
        elif kind == 2:
            conversations.append([_msg("user", f"Hi {i}"), _msg("assistant", "Hello"), _msg("user", "More " * (i % 40)), _msg("assistant", "Sure " * (i % 7 + 1))])
        else:
            conversations.append([_msg("user", "Long " * 80 + str(i)), _msg("assistant", "x")])
    return conversations


def _prepare(out_dir: Path, *, num_workers: int = 2) -> dict:
    return prepare(_conversations(), out_dir, val_per_mille=200, num_workers=num_workers, source="unit", revision="r", shards=["a"])


def _expected(split: str) -> list[tuple[np.ndarray, np.ndarray]]:
    return [encode_conversation(m, TOK) for m in _conversations() if is_val_prompt(m, per_mille=200) == (split == "val")]


def test_each_split_is_its_conversations_in_input_order(tmp_path: Path) -> None:
    _prepare(tmp_path)
    for split in ("train", "val"):
        expected = _expected(split)
        assert np.array_equal(np.fromfile(tmp_path / f"{split}.bin", dtype=np.uint16), np.concatenate([ids for ids, _ in expected]))
        assert np.array_equal(np.fromfile(tmp_path / f"{split}_mask.bin", dtype=np.uint8), np.concatenate([mask for _, mask in expected]))


def test_metadata_counts_and_fields(tmp_path: Path) -> None:
    meta = _prepare(tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text()) == meta
    for split in ("train", "val"):
        expected = _expected(split)
        assert meta[split] == {
            "conversations": len(expected),
            "tokens": sum(len(ids) for ids, _ in expected),
            "supervised_tokens": sum(int(mask.sum()) for _, mask in expected),
        }
    assert meta["conversations_read"] == 400 and meta["val"]["conversations"] > 0
    assert meta["format"] == "sft" and meta["template"] == "chatml"
    assert meta["vocab_size"] == 50259 and meta["eot_id"] == 50256
    assert meta["special_tokens"] == {"<|im_start|>": 50257, "<|im_end|>": 50258}
    assert meta["dtype"] == "uint16" and meta["mask_dtype"] == "uint8" and meta["val_per_mille"] == 200
    assert meta["source"] == "unit" and meta["revision"] == "r" and meta["shards"] == ["a"] and meta["max_conversations"] is None


def test_output_ignores_the_worker_count(tmp_path: Path) -> None:
    _prepare(tmp_path / "a", num_workers=1)
    _prepare(tmp_path / "b", num_workers=3)
    for name in ("train.bin", "train_mask.bin", "val.bin", "val_mask.bin", "meta.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_an_empty_split_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="every split must hold at least one conversation, received: 0 val conversations out of 1 read"):
        prepare([[_msg("user", "Name three primes."), _msg("assistant", "2, 3, 5")]], tmp_path,
                val_per_mille=5, num_workers=1, source="unit", revision="r", shards=[])
    assert not (tmp_path / "meta.json").exists()


def test_parse_args_defaults() -> None:
    args = _parse_args([])
    assert args.out_dir == DATASETS_DIR / "tulutalk-chatml" and args.val_per_mille == 5
    assert args.revision == REVISION and args.max_conversations is None and args.num_workers >= 1


@pytest.mark.parametrize("argv", [
    ["--val-per-mille", "0"], ["--val-per-mille", "1000"], ["--max-conversations", "0"], ["--num-workers", "0"],
])
def test_parse_args_rejects_bad_values(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parse_args(argv)
