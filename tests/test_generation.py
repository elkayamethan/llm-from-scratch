from typing import Any

import pytest
import torch
from torch import nn

from _models import scrambled  # pyright: ignore[reportMissingImports]
from architecture.models import GPT, Scratch
from common.config.schemas import GPTConfig, ScratchConfig
from inference import generate

END = 129


def _scratch(**overrides: Any) -> Scratch:
    torch.manual_seed(0)
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=32, embedding_dim=64, n_heads=4, n_kv_heads=2,
        n_transformer_layers=3, ffn_dim=96, vocab_size=136, tokenizer_vocab_size=130, attention_impl="manual",
    ) | overrides
    return scrambled(Scratch(ScratchConfig(**kwargs)))


def _gpt(cfg: GPTConfig, **overrides: Any) -> GPT:
    torch.manual_seed(0)
    return scrambled(GPT(cfg.model_copy(update=overrides)))


def _prompts(*lengths: int, high: int = END) -> list[list[int]]:
    torch.manual_seed(1)
    return [torch.randint(0, high, (n,)).tolist() for n in lengths]


def _greedy_reference(model: nn.Module, prompt: list[int], steps: int) -> list[int]:
    """Re-runs the whole sequence for every new token and takes the argmax"""
    sequence = list(prompt)
    with torch.no_grad():
        for _ in range(steps):
            sequence.append(int(model(torch.tensor([sequence]))[0, -1].argmax()))
    return sequence[len(prompt):]


@pytest.mark.parametrize("architecture, use_cache", [("gpt2", False), ("scratch", False), ("scratch", True)])
def test_greedy_generation_matches_a_token_by_token_reference(tiny_model_cfg: GPTConfig, architecture: str, use_cache: bool) -> None:
    model: nn.Module = _gpt(tiny_model_cfg) if architecture == "gpt2" else _scratch()
    prompt = _prompts(5, high=64)[0]
    out = generate(model, [prompt], 16, 8, use_cache=use_cache)
    assert out == [_greedy_reference(model, prompt, 8)]


@pytest.mark.parametrize("use_cache", [False, True])
def test_a_ragged_batch_generates_what_each_prompt_generates_alone(use_cache: bool) -> None:
    model, prompts = _scratch(), _prompts(3, 9, 5, 1)
    together = generate(model, prompts, 32, 10, use_cache=use_cache)
    assert together == [generate(model, [prompt], 32, 10, use_cache=use_cache)[0] for prompt in prompts]
    assert [len(tokens) for tokens in together] == [10] * 4


def test_generation_stops_at_the_first_stop_id_and_keeps_it() -> None:
    model, prompts = _scratch(), _prompts(4, 6)
    full = generate(model, prompts, 32, 8, use_cache=True)
    stop = full[0][2]
    stopped = generate(model, prompts, 32, 8, stop_ids={stop}, use_cache=True)
    assert stopped[0][-1] == stop and len(stopped[0]) <= 3
    assert stopped == [tokens[:tokens.index(stop) + 1] if stop in tokens else tokens for tokens in full]


def test_a_document_masked_model_stops_at_its_end_id() -> None:
    prompt = _prompts(6)[0]
    full = generate(_scratch(), [prompt], 32, 8, use_cache=True)[0]
    end_id = next(token for token in full[1:] if token not in prompt)
    stopped = generate(_scratch(document_end_id=end_id), [prompt], 32, 8, use_cache=True)[0]
    assert stopped == full[:full.index(end_id) + 1]


def test_prompts_of_a_document_masked_model_must_not_contain_its_end_id() -> None:
    with pytest.raises(ValueError, match="prompts must not contain the model's document_end_id, received: 129 in prompt 1"):
        generate(_scratch(document_end_id=END), [[1, 2], [3, END, 4]], 32, 4)


def test_generation_never_emits_ids_at_or_above_vocab_size(tiny_model_cfg: GPTConfig) -> None:
    torch.manual_seed(2)
    model = _gpt(tiny_model_cfg)
    prompts = _prompts(*[3] * 8, high=64)
    sampled = generate(model, prompts, 16, 12, vocab_size=50, temperature=1.0)
    greedy = generate(model, prompts, 16, 12, vocab_size=50)
    assert max(max(tokens) for tokens in sampled + greedy) < 50


def test_greedy_generation_draws_no_random_numbers() -> None:
    model, prompts = _scratch(), _prompts(4, 2)
    torch.manual_seed(5)
    state = torch.get_rng_state()
    generate(model, prompts, 32, 6, use_cache=True)
    assert torch.equal(torch.get_rng_state(), state)


def test_sampling_follows_the_global_seed_and_top_k_1_is_greedy() -> None:
    model, prompts = _scratch(), _prompts(4, 7)
    torch.manual_seed(3)
    first = generate(model, prompts, 32, 8, temperature=1.0, use_cache=True)
    torch.manual_seed(3)
    assert generate(model, prompts, 32, 8, temperature=1.0, use_cache=True) == first
    assert generate(model, prompts, 32, 8, temperature=1.0, top_k=1) == generate(model, prompts, 32, 8)


def test_generation_must_fit_the_context() -> None:
    with pytest.raises(ValueError, match="the longest prompt plus max_new_tokens must fit in context_length, received: prompt=30, max_new_tokens=5, context_length=32"):
        generate(_scratch(), [[1] * 4, [1] * 30], 32, 5)


def test_cache_needs_a_model_that_supports_it(tiny_model_cfg: GPTConfig) -> None:
    with pytest.raises(TypeError, match="use_cache needs a model with new_kv_cache\\(\\), received: GPT"):
        generate(_gpt(tiny_model_cfg), [[1, 2]], 16, 1, use_cache=True)


@pytest.mark.parametrize("prompts, kwargs, match", [
    ([], {}, r"prompts must be a non-empty list of non-empty token lists, received: lengths \[\]"),
    ([[1], []], {}, r"prompts must be a non-empty list of non-empty token lists, received: lengths \[1, 0\]"),
    ([[1]], {"max_new_tokens": 0}, "max_new_tokens must be > 0, received: 0"),
    ([[1]], {"temperature": -1.0}, "temperature must be >= 0, received: -1.0"),
    ([[1]], {"top_k": 0}, "top_k must be > 0 or None, received: 0"),
])
def test_generate_validates_its_arguments(prompts: list[list[int]], kwargs: dict[str, Any], match: str) -> None:
    kwargs = {"max_new_tokens": 4} | kwargs
    with pytest.raises(ValueError, match=match):
        generate(_scratch(), prompts, 32, kwargs.pop("max_new_tokens"), **kwargs)


def test_generation_runs_in_eval_mode_and_restores_training_mode(tiny_model_cfg: GPTConfig) -> None:
    model = _gpt(tiny_model_cfg, drop_rate=0.5).train()
    prompts = _prompts(3, 5, high=64)
    assert generate(model, prompts, 16, 8) == generate(model, prompts, 16, 8)
    assert model.training
