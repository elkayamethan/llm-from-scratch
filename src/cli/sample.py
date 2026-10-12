import argparse
import sys
import time
import torch

from pathlib import Path
from common.device import resolve_device, supports_bf16
from data.tokenizer import ChatMLTokenizer
from inference import SupportsKVCache, generate, load_model, tokenizer_for


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate from a checkpoint - continue raw text, or answer one chat message.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="a checkpoint written by train")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="raw text to continue")
    source.add_argument("--chat", help="a user message, sent through the ChatML template")
    parser.add_argument("--system", default=None, help="an optional system message before the --chat message")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="most tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    parser.add_argument("--top-k", type=int, default=None, help="sample among the k most likely tokens")
    parser.add_argument("--seed", type=int, default=0, help="seed of torch's global generator, used when sampling")
    parser.add_argument("--device", default=None, help="default is the available accelerator")
    parser.add_argument("--bf16", action="store_true", help="decode under bf16 autocast when the device supports it")
    args = parser.parse_args(argv)

    if args.max_new_tokens <= 0:
        parser.error(f"--max-new-tokens must be > 0, received: {args.max_new_tokens}")
    if args.temperature < 0:
        parser.error(f"--temperature must be >= 0, received: {args.temperature}")
    if args.top_k is not None and args.top_k <= 0:
        parser.error(f"--top-k must be > 0, received: {args.top_k}")
    if args.system is not None and args.chat is None:
        parser.error("--system needs --chat")
    return args


def main(argv: list[str] | None = None) -> None:
    """
    Prints one completion to stdout, then its token count, stop reason and speed to stderr

    Note: generation stops at the end-of-text token, and in chat also at <|im_end|>, the stop token is not printed.
    """

    args = _parse_args(argv)
    device = resolve_device(args.device)
    model, cfg = load_model(args.checkpoint, device=device)
    tokenizer = tokenizer_for(cfg.model)
    stop_ids = {tokenizer.eot_id}

    if args.chat is None:
        prompt = tokenizer.encode(args.prompt)
    else:
        if not isinstance(tokenizer, ChatMLTokenizer):
            raise ValueError(f"--chat needs a model with ChatML's tokenizer, received: a model with {tokenizer.vocab_size} token ids")
        system = [{"role": "system", "content": args.system}] if args.system is not None else []
        prompt = tokenizer.encode_chat(tokenizer.render(system + [{"role": "user", "content": args.chat}]))
        stop_ids.add(tokenizer.im_end_id)

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    tokens = generate(
        model,
        [prompt],
        cfg.model.context_length,
        args.max_new_tokens,
        stop_ids=stop_ids,
        vocab_size=tokenizer.vocab_size,
        temperature=args.temperature,
        top_k=args.top_k,
        use_cache=isinstance(model, SupportsKVCache),
        autocast_dtype=torch.bfloat16 if args.bf16 and supports_bf16(device) else None,
    )[0]
    rate = len(tokens) / (time.perf_counter() - start)

    if tokens[-1] in stop_ids:
        print(tokenizer.decode(tokens[:-1]))
        reason = f"stopped at {tokenizer.decode(tokens[-1:])}"
    else:
        print(tokenizer.decode(tokens))
        reason = "max_new_tokens reached"
    print(f"[{len(tokens)} new tokens, {reason}, {rate:.1f} tokens/s]", file=sys.stderr)


if __name__ == "__main__":
    main()
