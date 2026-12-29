"""Continue a prompt with greedy decoding and a fixed-size recurrent state."""

import argparse
from pathlib import Path

import torch

from forecast import ForecastLM
from forecast.tokenization import load_tokenizer


@torch.inference_mode()
def generate(model, ids, max_new_tokens, chunk_size, eos=2):
    state = None
    for chunk in ids.split(chunk_size, dim=1):
        logits, state = model(chunk, state, last_only=True)
    output = []
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        index = token.item()
        if index == eos:
            break
        output.append(index)
        if step + 1 < max_new_tokens:
            logits, state = model(token, state, last_only=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Directory of Forecast weights")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Llama 2 tokenizer.json")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--backend", choices=("torch", "fla"), default="torch")
    args = parser.parse_args()
    if min(args.chunk_size, args.max_new_tokens) < 1:
        parser.error("Chunk size and generation length must be positive")
    tokenizer = load_tokenizer(args.tokenizer)
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not prompt:
        parser.error("Prompt must contain at least one token")
    device, dtype = "cpu", torch.float32
    if args.backend == "fla":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("The FLA backend requires a CUDA device with BF16 support")
        device, dtype = "cuda", torch.bfloat16
    model = ForecastLM.from_pretrained(args.model, backend=args.backend, device=device, dtype=dtype)
    ids = torch.tensor([prompt], device=device)
    output = generate(model, ids, args.max_new_tokens, args.chunk_size)
    print(tokenizer.decode(prompt + output))


if __name__ == "__main__":
    main()
