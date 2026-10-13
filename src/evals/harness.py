import json
import torch

from typing import Any
from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
from inference import generate, continuation_logprobs, SupportsKVCache
from torch import nn
from data.tokenizer import Tokenizer, GPT2Tokenizer, ChatMLTokenizer


class HarnessLM(TemplateLM):
    """
    lm-eval's view of one model.

    Note: scoring and generation happens on the model's device.
    Note: text is tokenized as in training (GPT2's BPE, and for a chat tokenizer - ChatML text the way encode_chat reads it).
    """

    def __init__(
        self, 
        model: nn.Module, 
        tokenizer: Tokenizer, 
        context_length: int, 
        *,
        max_batch_tokens: int = 4096, 
        generation_batch_size: int = 32, 
        autocast_dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()

        if generation_batch_size <= 0:
            raise ValueError(f"generation_batch_size must be > 0, received: {generation_batch_size}")

        self.model = model
        self._tokenizer = tokenizer
        self.context_length = context_length
        self.max_batch_tokens = max_batch_tokens
        self.generation_batch_size = generation_batch_size
        self.autocast_dtype = autocast_dtype
        self.generation_stats = {"requests": 0, "new_tokens": 0, "max_new_tokens_reached": 0}

    @property
    def eot_token_id(self) -> int:
        return self._tokenizer.eot_id

    @property
    def max_length(self) -> int:
        return self.context_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def tokenizer_name(self) -> str:
        return "gpt2-chatml" if isinstance(self._tokenizer, ChatMLTokenizer) else "gpt2"


    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs) -> list[int]:
        """Returns the ids of string: ChatML text through encode_chat for a chat tokenizer - GPT2's BPE otherwise"""

        if isinstance(self._tokenizer, ChatMLTokenizer):
            return self._tokenizer.encode_chat(string)
        else:
            return self._tokenizer.encode(string)


    def apply_chat_template(self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
        """Returns the conversation as ChatML text, ending on an open assistant turn when add_generation_prompt"""

        if not isinstance(self._tokenizer, ChatMLTokenizer):
            raise ValueError(f"the chat template needs ChatML's tokenizer, received: {type(self._tokenizer).__name__}")
        else:
            return self._tokenizer.render(chat_history, add_generation_prompt=add_generation_prompt)


    def _loglikelihood_tokens(self, requests: list[tuple[tuple[str, str], list[int], list[int]]], disable_tqdm: bool = False, **kwargs) -> list[tuple[float, bool]]:
        return continuation_logprobs(
            self.model,
            [(context, continuation) for _, context, continuation in requests],
            self.max_length,
            max_batch_tokens=self.max_batch_tokens,
            autocast_dtype=self.autocast_dtype,
        )


    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        """
        Returns each text's total log-likelihood (every token scored once).

        Note: a text longer than max_length is scored in disjoint windows - the first is conditioned on EOT, each later one on the tokens before it in its window.
        """

        windows: list[tuple[list[int], list[int]]] = []
        owners: list[int] = []

        for index, request in enumerate(requests):
            (text, ) = request.arguments
            for window in get_rolling_token_windows(token_list=self.tok_encode(text), prefix_token=self.prefix_token_id, max_seq_len=self.max_length, context_len=1):
                windows.append(make_disjoint_window(window))
                owners.append(index)

        totals = [0.0] * len(requests)
        scores = continuation_logprobs(
            self.model,
            windows,
            self.max_length,
            max_batch_tokens=self.max_batch_tokens,
            autocast_dtype=self.autocast_dtype,
        )
        for owner, (logprob, _) in zip(owners, scores):
            totals[owner] += logprob
        
        return totals


    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        """
        Returns each request's continuation, cut before the first of its 'until' strings

        Note: generation stops early only at EOT, and at <|im_end|> for a chat tokenizer, 'until' strings cut the decoded text afterwards.
        Note: do_sample=False is greedy, otherwise, the temperature decides, 0 (default) being greedy.
        """

        stop_ids = {self.eot_token_id}
        if isinstance(self._tokenizer, ChatMLTokenizer):
            stop_ids.add(self._tokenizer.im_end_id)

        groups: dict[str, list[int]] = {}
        for index, request in enumerate(requests):
            groups.setdefault(json.dumps(request.arguments[1], sort_keys=True), []).append(index)

        results = [""] * len(requests)
        for indices in groups.values():
            until, max_new_tokens, temperature = self._generation_settings(requests[indices[0]].arguments[1])
            prompts = {index: self.tok_encode(requests[index].arguments[0])[-(self.max_length - max_new_tokens):] for index in indices}
            ordered = sorted(indices, key=lambda index: len(prompts[index]), reverse=True)

            for start in range(0, len(ordered), self.generation_batch_size):
                batch = ordered[start:start + self.generation_batch_size]
                outputs = generate(
                    self.model,
                    [prompts[index] for index in batch],
                    self.max_length,
                    max_new_tokens,
                    stop_ids=stop_ids,
                    vocab_size=self._tokenizer.vocab_size,
                    temperature=temperature,
                    use_cache=isinstance(self.model, SupportsKVCache),
                    autocast_dtype=self.autocast_dtype,
                )

                for index, tokens in zip(batch, outputs):
                    stopped = bool(tokens) and tokens[-1] in stop_ids
                    text = self._tokenizer.decode(tokens[:-1] if stopped else tokens)
                    for stop in until:
                        if stop:
                            text = text.split(stop)[0]
                    results[index] = text

                    self.generation_stats["requests"] += 1
                    self.generation_stats["new_tokens"] += len(tokens)
                    self.generation_stats["max_new_tokens_reached"] += not stopped and len(tokens) == max_new_tokens

        return results


    def _generation_settings(self, gen_kwargs: dict[str, Any]) -> tuple[list[str], int, float]:
        """
        Returns a request's until strings, max_new_tokens and temperature

        Note: raises on any generation kwarg other than until, max_gen_toks, do_sample and temperature.
        """

        kwargs = dict(gen_kwargs)
        raw_until = kwargs.pop("until", None)
        until = [] if raw_until is None else [raw_until] if isinstance(raw_until, str) else list(raw_until)
        max_new_tokens = int(kwargs.pop("max_gen_toks", self.max_gen_toks))
        do_sample = kwargs.pop("do_sample", None)
        temperature = 0.0 if do_sample is False else float(kwargs.pop("temperature", 0.0))
        kwargs.pop("temperature", None)

        if kwargs:
            raise ValueError(f"generation kwargs must be among until, max_gen_toks, do_sample and temperature, received: {sorted(kwargs)}")
        if max_new_tokens >= self.max_length:
            raise ValueError(f"max_gen_toks must be < max_length, received: max_gen_toks={max_new_tokens}, max_length={self.max_length}")

        return until, max_new_tokens, temperature
