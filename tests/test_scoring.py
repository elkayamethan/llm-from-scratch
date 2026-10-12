from typing import Any

import pytest
import torch
from torch import nn

from _models import scrambled  # pyright: ignore[reportMissingImports]
from architecture.models import GPT, Scratch
from common.config.schemas import GPTConfig, ScratchConfig
from inference import continuation_logprobs


def _scratch(**overrides: Any) -> Scratch:
    torch.manual_seed(0)
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=16, embedding_dim=32, n_heads=4, n_kv_heads=2,
        n_transformer_layers=2, ffn_dim=48, vocab_size=64, tokenizer_vocab_size=60, attention_impl="sdpa",
    ) | overrides
    return scrambled(Scratch(ScratchConfig(**kwargs)))


def _requests(*shapes: tuple[int, int], seed: int = 1) -> list[tuple[list[int], list[int]]]:
    torch.manual_seed(seed)
    return [(torch.randint(0, 60, (c,)).tolist(), torch.randint(0, 60, (n,)).tolist()) for c, n in shapes]


def _reference(model: nn.Module, context: list[int], continuation: list[int]) -> tuple[float, bool]:
    """Scores one request alone: the last continuation_length predictions of one forward over context + continuation[:-1]"""
    with torch.no_grad():
        logits = model(torch.tensor([context + continuation[:-1]]))[0, -len(continuation):]
    logprobs = logits.log_softmax(dim=-1)
    target = torch.tensor(continuation)
    return logprobs[torch.arange(len(continuation)), target].sum().item(), bool((logits.argmax(dim=-1) == target).all())


@pytest.mark.parametrize("architecture", ["gpt2", "scratch"])
def test_logprob_is_the_sum_over_the_continuation_tokens(tiny_model_cfg: GPTConfig, architecture: str) -> None:
    torch.manual_seed(0)
    model: nn.Module = scrambled(GPT(tiny_model_cfg)) if architecture == "gpt2" else _scratch()
    requests = _requests((5, 3), (1, 1), (9, 6))
    scores = continuation_logprobs(model, requests, 16)
    for (logprob, greedy), (context, continuation) in zip(scores, requests):
        expected_logprob, expected_greedy = _reference(model, context, continuation)
        assert logprob == pytest.approx(expected_logprob, abs=1e-4) and greedy == expected_greedy


def test_batching_and_order_do_not_change_the_scores() -> None:
    model = _scratch()
    requests = _requests(*[(c, n) for c, n in zip([1, 7, 3, 12, 5, 9, 2, 6], [4, 1, 6, 2, 3, 5, 1, 8])])
    one_batch = continuation_logprobs(model, requests, 16, max_batch_tokens=1024)
    small_batches = continuation_logprobs(model, requests, 16, max_batch_tokens=16)
    alone = [continuation_logprobs(model, [request], 16)[0] for request in requests]
    for a, b, c in zip(one_batch, small_batches, alone):
        assert a[0] == pytest.approx(c[0], abs=1e-4) and b[0] == pytest.approx(c[0], abs=1e-4) and a[1] == b[1] == c[1]


def test_greedy_flag_is_true_only_when_every_token_is_the_argmax() -> None:
    model = _scratch()
    context = _requests((6, 1))[0][0]
    greedy = []
    with torch.no_grad():
        for _ in range(4):
            greedy.append(int(model(torch.tensor([context + greedy]))[0, -1].argmax()))
    wrong_last = greedy[:-1] + [(greedy[-1] + 1) % 60]
    [(_, all_greedy), (_, not_greedy)] = continuation_logprobs(model, [(context, greedy), (context, wrong_last)], 16)
    assert all_greedy and not not_greedy


def test_a_long_request_keeps_its_last_context_length_plus_one_tokens() -> None:
    model = _scratch()
    context, continuation = _requests((30, 5))[0]
    [(long, long_greedy)] = continuation_logprobs(model, [(context, continuation)], 16)
    [(cut, cut_greedy)] = continuation_logprobs(model, [(context[-12:], continuation)], 16)
    assert long == pytest.approx(cut, abs=1e-6) and long_greedy == cut_greedy
    assert long == pytest.approx(_reference(model, context[-12:], continuation)[0], abs=1e-4)


def test_scoring_runs_in_eval_mode_and_restores_training_mode(tiny_model_cfg: GPTConfig) -> None:
    model = scrambled(GPT(tiny_model_cfg.model_copy(update={"drop_rate": 0.5}))).train()
    requests = _requests((5, 4), (3, 2))
    assert continuation_logprobs(model, requests, 16) == continuation_logprobs(model, requests, 16)
    assert model.training


@pytest.mark.parametrize("requests, kwargs, match", [
    ([([], [1])], {}, r"every request needs a context and a continuation, received: request 0 with lengths \(0, 1\)"),
    ([([1], [2]), ([1], [])], {}, r"every request needs a context and a continuation, received: request 1 with lengths \(1, 0\)"),
    ([([1], list(range(17)))], {}, "a continuation must fit in context_length, received: 17 tokens in request 0, context_length=16"),
    ([([1], [2])], {"max_batch_tokens": 15}, "max_batch_tokens must be >= context_length, received: max_batch_tokens=15, context_length=16"),
])
def test_continuation_logprobs_validates_its_requests(requests: list[tuple[list[int], list[int]]], kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        continuation_logprobs(_scratch(), requests, 16, **kwargs)
