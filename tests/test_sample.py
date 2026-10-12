from pathlib import Path
from typing import Any

import pytest
import torch
from torch.optim import AdamW

import cli.sample
from _models import scrambled  # pyright: ignore[reportMissingImports]
from architecture.models import Scratch
from cli.sample import main
from common.checkpoint import save_checkpoint
from common.config.schemas import RunConfig, ScratchConfig, TrainingConfig
from data.tokenizer import ChatMLTokenizer, GPT2Tokenizer
from inference import generate
from training import param_groups


def _checkpoint(tmp_path: Path, train_cfg: TrainingConfig, **overrides: Any) -> tuple[Path, Scratch]:
    torch.manual_seed(0)
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=64, embedding_dim=32, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=48, vocab_size=50304, tokenizer_vocab_size=50257, attention_impl="manual",
    ) | overrides
    cfg = ScratchConfig(**kwargs)
    model = scrambled(Scratch(cfg))
    run_cfg = RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=cfg, training=train_cfg)
    save_checkpoint(tmp_path / "final.pt", model=model, optimizer=AdamW(param_groups(model, 0.1)), global_step=1, epoch=0, run_cfg=run_cfg)
    return tmp_path / "final.pt", model


def test_sample_prints_the_greedy_continuation_of_a_raw_prompt(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str]) -> None:
    path, model = _checkpoint(tmp_path, tiny_train_cfg)
    tok = GPT2Tokenizer()
    main(["--checkpoint", str(path), "--prompt", "Once upon a time", "--max-new-tokens", "6", "--device", "cpu"])
    tokens = generate(model, [tok.encode("Once upon a time")], 64, 6)[0]
    out, err = capsys.readouterr()
    assert out == tok.decode(tokens) + "\n"
    assert err.startswith("[6 new tokens, max_new_tokens reached, ")


def test_chat_sends_the_template_and_stops_at_the_end_of_the_turn(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, model = _checkpoint(tmp_path, tiny_train_cfg, tokenizer_vocab_size=50259, document_end_id=50256)
    tok = ChatMLTokenizer()
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(cli.sample, "generate", lambda *args, **kwargs: calls.append(kwargs) or generate(*args, **kwargs))
    main(["--checkpoint", str(path), "--chat", "Hi there", "--system", "Be brief.", "--max-new-tokens", "5", "--device", "cpu"])
    prompt = tok.encode_chat(tok.render([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi there"}]))
    tokens = generate(model, [prompt], 64, 5, stop_ids={50256, 50258}, use_cache=True)[0]
    assert set(calls[0]["stop_ids"]) == {50256, 50258} and calls[0]["use_cache"] is True
    assert capsys.readouterr().out == tok.decode([t for t in tokens if t not in (50256, 50258)]) + "\n"


def test_sample_prints_the_reply_without_its_stop_token(tmp_path: Path, tiny_train_cfg: TrainingConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    path, _ = _checkpoint(tmp_path, tiny_train_cfg, tokenizer_vocab_size=50259, document_end_id=50256)
    reply = ChatMLTokenizer().encode("Hello!") + [50258]
    monkeypatch.setattr(cli.sample, "generate", lambda *args, **kwargs: [reply])
    main(["--checkpoint", str(path), "--chat", "Hi", "--device", "cpu"])
    out, err = capsys.readouterr()
    assert out == "Hello!\n" and err.startswith(f"[{len(reply)} new tokens, stopped at <|im_end|>, ")


def test_chat_needs_a_chat_model(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    path, _ = _checkpoint(tmp_path, tiny_train_cfg)
    with pytest.raises(ValueError, match="--chat needs a model with ChatML's tokenizer, received: a model with 50257 token ids"):
        main(["--checkpoint", str(path), "--chat", "Hi", "--device", "cpu"])


@pytest.mark.parametrize("extra, message", [
    (["--prompt", "a", "--max-new-tokens", "0"], "--max-new-tokens must be > 0, received: 0"),
    (["--prompt", "a", "--temperature", "-1"], "--temperature must be >= 0, received: -1.0"),
    (["--prompt", "a", "--top-k", "0"], "--top-k must be > 0, received: 0"),
    (["--prompt", "a", "--system", "Be brief."], "--system needs --chat"),
    (["--prompt", "a", "--chat", "b"], "not allowed with argument"),
])
def test_sample_rejects_invalid_arguments(extra: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--checkpoint", "unused.pt", *extra])
    assert message in capsys.readouterr().err
