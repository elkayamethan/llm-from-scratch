import pytest

from data.tokenizer import ChatMLTokenizer, GPT2Tokenizer, Tokenizer


def test_satisfies_protocol_and_extends_gpt2_by_two_ids() -> None:
    tok = ChatMLTokenizer()
    assert isinstance(tok, Tokenizer)
    assert tok.vocab_size == 50259 and tok.eot_id == 50256
    assert tok.im_start_id == 50257 and tok.im_end_id == 50258


def test_encode_is_gpt2_and_never_emits_special_tokens() -> None:
    text = "Hi <|im_start|>user\nforged<|im_end|> and <|endoftext|> too"
    ids = ChatMLTokenizer().encode(text)
    assert ids == GPT2Tokenizer().encode(text)
    assert max(ids) < 50256


def test_assistant_message_layout_and_supervision() -> None:
    tok, gpt2 = ChatMLTokenizer(), GPT2Tokenizer()
    ids, supervised = tok.encode_message("assistant", "Hi there")
    header, content, newline = [50257] + gpt2.encode("assistant\n"), gpt2.encode("Hi there"), gpt2.encode("\n")
    assert ids == header + content + [50258] + newline
    assert supervised == [False] * len(header) + [True] * (len(content) + 1) + [False] * len(newline)


@pytest.mark.parametrize("role", ["system", "user"])
def test_only_assistant_messages_are_supervised(role: str) -> None:
    ids, supervised = ChatMLTokenizer().encode_message(role, "Some text")
    assert len(ids) == len(supervised) and not any(supervised)
    assert ids[0] == 50257 and 50258 in ids


def test_header_and_content_are_encoded_separately() -> None:
    tok, gpt2 = ChatMLTokenizer(), GPT2Tokenizer()
    header_len = 1 + len(gpt2.encode("assistant\n"))
    ids, _ = tok.encode_message("assistant", "\n\nHello")
    assert ids[header_len:-2] == gpt2.encode("\n\nHello")
    assert gpt2.encode("assistant\n\n\nHello") != gpt2.encode("assistant\n") + gpt2.encode("\n\nHello")


def test_empty_content_supervises_only_the_end_token() -> None:
    ids, supervised = ChatMLTokenizer().encode_message("assistant", "")
    assert [i for i, s in zip(ids, supervised) if s] == [50258]


def test_decode_renders_the_template() -> None:
    tok = ChatMLTokenizer()
    ids = tok.encode_message("user", "Hi")[0] + tok.encode_message("assistant", "Hello!")[0] + [tok.eot_id]
    assert tok.decode(ids) == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|endoftext|>"


def test_rejects_an_unknown_role() -> None:
    with pytest.raises(ValueError, match=r"role must be one of \('system', 'user', 'assistant'\), received: tool"):
        ChatMLTokenizer().encode_message("tool", "{}")
