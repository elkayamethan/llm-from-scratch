from typing import Any

import pytest

pytest.importorskip("lm_eval")

import torch
from lm_eval.api.instance import Instance, OutputType

import evals.harness
from _models import scrambled  # pyright: ignore[reportMissingImports]
from architecture.models import Scratch
from common.config.schemas import ScratchConfig
from data.tokenizer import ChatMLTokenizer, GPT2Tokenizer
from evals import HarnessLM
from inference import continuation_logprobs, generate

GPT2 = GPT2Tokenizer()


def _lm(*, chat: bool = False, context_length: int = 64, **kwargs: Any) -> HarnessLM:
    torch.manual_seed(0)
    cfg = ScratchConfig(
        architecture="scratch", context_length=context_length, embedding_dim=32, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=48, vocab_size=50304, tokenizer_vocab_size=50259 if chat else 50257, document_end_id=50256 if chat else None, attention_impl="manual",
    )
    return HarnessLM(scrambled(Scratch(cfg)), ChatMLTokenizer() if chat else GPT2Tokenizer(), context_length, **kwargs)


def _requests(request_type: OutputType, *arguments: tuple[Any, ...]) -> list[Instance]:
    return [Instance(request_type=request_type, doc={}, arguments=args, idx=0) for args in arguments]


def test_loglikelihood_encodes_requests_the_way_the_harness_does() -> None:
    lm = _lm()
    scores = lm.loglikelihood(_requests("loglikelihood", ("The cat sat on the", " mat"), ("Answer: ", "yes"), ("", "Hello world")))
    pairs = [
        (GPT2.encode("The cat sat on the"), GPT2.encode(" mat")),
        (GPT2.encode("Answer:"), GPT2.encode(" yes")),
        ([GPT2.eot_id], GPT2.encode("Hello world")),
    ]
    assert scores == pytest.approx(continuation_logprobs(lm.model, pairs, 64))


def test_rolling_loglikelihood_of_a_short_text_is_its_log_probability_after_eot() -> None:
    lm = _lm()
    text = "A short document that fits in one window."
    [total] = lm.loglikelihood_rolling(_requests("loglikelihood_rolling", (text,)))
    [(expected, _)] = continuation_logprobs(lm.model, [([GPT2.eot_id], GPT2.encode(text))], 64)
    assert total == pytest.approx(expected, abs=1e-4)


def test_rolling_loglikelihood_scores_every_token_of_a_long_text_once() -> None:
    lm = _lm(context_length=16)
    text = "Rolling windows split a long text into pieces that each fit the context, so every token is scored exactly once and the total does not depend on where the text was cut."
    tokens = GPT2.encode(text)
    n = len(tokens)
    assert n == 35
    windows = [([GPT2.eot_id], tokens[:16]), (tokens[15:16], tokens[16:32]), (tokens[n - 17:32], tokens[32:])]
    [total] = lm.loglikelihood_rolling(_requests("loglikelihood_rolling", (text,)))
    assert total == pytest.approx(sum(score for score, _ in continuation_logprobs(lm.model, windows, 16)), abs=1e-4)


def test_generate_until_returns_the_greedy_text_cut_before_the_first_until_string() -> None:
    lm = _lm()
    tokens = generate(lm.model, [GPT2.encode("Once upon a time")], 64, 12)[0]
    full_text = GPT2.decode(tokens)
    until = GPT2.decode(tokens[5:7])
    [text] = lm.generate_until(_requests("generate_until", ("Once upon a time", {"until": [until], "max_gen_toks": 12, "do_sample": False})))
    assert text == full_text.split(until)[0] and len(text) < len(full_text)


def test_generate_until_stops_at_the_end_of_the_turn_and_drops_it(monkeypatch: pytest.MonkeyPatch) -> None:
    lm, tok = _lm(chat=True), ChatMLTokenizer()
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    reply = tok.encode("Hi!") + [tok.im_end_id]
    monkeypatch.setattr(evals.harness, "generate", lambda *args, **kwargs: calls.append((args, kwargs)) or [reply])
    context = lm.apply_chat_template([{"role": "user", "content": "Hello"}])
    [text] = lm.generate_until(_requests("generate_until", (context, {"until": [], "max_gen_toks": 8})))
    (args, kwargs), = calls
    assert text == "Hi!"
    assert args[1] == [tok.encode_chat(context)] and args[3] == 8
    assert set(kwargs["stop_ids"]) == {50256, 50258} and kwargs["use_cache"] is True and kwargs["temperature"] == 0.0


def test_generate_until_cuts_the_prompt_from_the_left(monkeypatch: pytest.MonkeyPatch) -> None:
    lm = _lm()
    prompts: list[list[int]] = []
    monkeypatch.setattr(evals.harness, "generate", lambda model, batch, *args, **kwargs: prompts.extend(batch) or [[] for _ in batch])
    context = " ".join(["word"] * 100)
    lm.generate_until(_requests("generate_until", (context, {"until": [], "max_gen_toks": 8})))
    assert prompts == [GPT2.encode(context)[-(64 - 8):]]


def test_generate_until_keeps_the_order_of_requests_across_batches() -> None:
    lm = _lm(generation_batch_size=2)
    contexts = ["One", "Two words here", "A much longer context than the others", "Four", "Five five"]
    requests = _requests("generate_until", *[(context, {"until": [], "max_gen_toks": 6}) for context in contexts])
    assert lm.generate_until(requests) == [lm.generate_until([request])[0] for request in requests]


@pytest.mark.parametrize("gen_kwargs, temperature", [
    ({"do_sample": False, "temperature": 0.7}, 0.0),
    ({"temperature": 0.7}, 0.7),
    ({"do_sample": True, "temperature": 0.7}, 0.7),
    ({}, 0.0),
])
def test_do_sample_false_is_greedy_and_otherwise_the_temperature_decides(gen_kwargs: dict[str, Any], temperature: float, monkeypatch: pytest.MonkeyPatch) -> None:
    temperatures: list[float] = []
    monkeypatch.setattr(evals.harness, "generate", lambda model, batch, *args, **kwargs: temperatures.append(kwargs["temperature"]) or [[1] for _ in batch])
    _lm().generate_until(_requests("generate_until", ("Hi", {"until": [], "max_gen_toks": 4, **gen_kwargs})))
    assert temperatures == [temperature]


def test_generate_until_rejects_generation_kwargs_it_does_not_implement() -> None:
    with pytest.raises(ValueError, match=r"generation kwargs must be among until, max_gen_toks, do_sample and temperature, received: \['top_p'\]"):
        _lm().generate_until(_requests("generate_until", ("Hi", {"until": [], "top_p": 0.9})))


def test_generation_stats_count_requests_tokens_and_cut_offs() -> None:
    lm = _lm()
    lm.generate_until(_requests("generate_until", *[(context, {"until": [], "max_gen_toks": 5}) for context in ("a", "b c", "d e f")]))
    assert lm.generation_stats == {"requests": 3, "new_tokens": 15, "max_new_tokens_reached": 3}


def test_chat_template_renders_chatml_that_tokenizes_like_training() -> None:
    lm, tok = _lm(chat=True), ChatMLTokenizer()
    text = lm.apply_chat_template([{"role": "user", "content": "Hi"}])
    assert text == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert lm.tok_encode(text) == tok.encode_message("user", "Hi")[0] + [50257] + tok.encode("assistant\n")
    assert lm.tokenizer_name == "gpt2-chatml" and _lm().tokenizer_name == "gpt2"


def test_chat_template_needs_a_chatml_tokenizer() -> None:
    with pytest.raises(ValueError, match="the chat template needs ChatML's tokenizer, received: GPT2Tokenizer"):
        _lm().apply_chat_template([{"role": "user", "content": "Hi"}])
