from collections.abc import Sequence

import tiktoken

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ROLES = ("system", "user", "assistant")


class ChatMLTokenizer:
    """tiktoken wrapper: GPT-2 BPE plus <|im_start|> and <|im_end|> as ids 50257 and 50258. 'encode' never outputs special tokens"""

    def __init__(self) -> None:
        base = tiktoken.get_encoding("gpt2")
        self._enc = tiktoken.Encoding(
            name="gpt2-chatml",
            pat_str=base._pat_str,
            mergeable_ranks=base._mergeable_ranks,
            special_tokens={
                **base._special_tokens,
                IM_START: base.n_vocab,
                IM_END: base.n_vocab + 1,
            },
        )
        self._newline = self._enc.encode_ordinary("\n")

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def eot_id(self) -> int:
        return self._enc.eot_token

    @property
    def im_start_id(self) -> int:
        return self._enc.encode_single_token(IM_START)

    @property
    def im_end_id(self) -> int:
        return self._enc.encode_single_token(IM_END)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self._enc.decode(list(ids))

    def encode_message(self, role: str, content: str) -> tuple[list[int], list[bool]]:
        r"""
        Returns the ids of '<|im_start|>{role}\n{content}<|im_end|>\n' and whether each id is a supervised target.

        Note: only an assistant's content and its <|im_end|> are supervised.
        Note: role, content and special tokens are encoded separately (so no merges between them).
        """

        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, received: {role}")
        header = [self.im_start_id] + self.encode(f"{role}\n")
        body = self.encode(content) + [self.im_end_id]

        return header + body + self._newline, [False] * len(header) + [role == "assistant"] * len(body) + [False] * len(self._newline)
