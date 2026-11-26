"""
Send the same prompt to several checkpoints and print what each one writes.

  python compare_prompts.py                                  # random English + random Spanish prompt
  python compare_prompts.py --prompt "The capital of France is"
  python compare_prompts.py --from_data english_wiki         # random snippet from the English val set
  python compare_prompts.py --include_phase1                 # also the two English-only checkpoints
  python compare_prompts.py --ckpts out/a/ckpt.pt out/b/ckpt.pt

By default it uses the four Spanish-phase checkpoints of scripts/exp1_frozen_half.sh and
scripts/exp2_unfrozen.sh. Every checkpoint gets the same random seed, so differences come
from the weights, not from sampling luck.
"""

import argparse
import os
import random

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import Tokenizer

EXPERIMENTS = [
    ("exp1 frozen-half", "out/exp1_frozen_half"),
    ("exp2 unfrozen", "out/exp2_unfrozen"),
]

PROMPTS = {
    "english": [
        "The history of the city begins in",
        "The French Revolution was a period of",
        "Albert Einstein was born in",
        "The river flows through the valley and",
        "In mathematics, a prime number is",
        "The company was founded in 1998 by",
        "The capital of Japan is",
        "During the Second World War, the",
    ],
    "spanish": [
        "La historia de la ciudad comienza en",
        "La Revolución francesa fue un periodo de",
        "Albert Einstein nació en",
        "El río atraviesa el valle y",
        "En matemáticas, un número primo es",
        "La empresa fue fundada en 1998 por",
        "La capital de Japón es",
        "Durante la Segunda Guerra Mundial, el",
    ],
}


def default_ckpts(include_phase1, a, b):
    out = []
    for label, root in EXPERIMENTS:
        names = ([f"1_{a}"] if include_phase1 else []) + [f"2_{b}_noloss", f"2_{b}_loss"]
        out += [(f"{label} / {n}", os.path.join(root, n, "ckpt.pt")) for n in names]
    return out


def load(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    kind = ckpt.get("tokenizer") or ("bytes" if ckpt["config"]["vocab_size"] < 50000 else "gpt2")
    return model, Tokenizer(kind), ckpt.get("domain_tags")


def data_prompt(data_dir, corpus, tok, n_tokens, rng):
    data = np.memmap(os.path.join(data_dir, corpus, "val.bin"), dtype=np.uint16, mode="r")
    for _ in range(100):  # start right after a document boundary, so the prompt is a real opening
        i = rng.randrange(len(data) - n_tokens - 1)
        ends = np.nonzero(data[i : i + 5000] == tok.eot)[0]
        if len(ends):
            s = i + int(ends[0]) + 1
            return tok.decode(data[s : s + n_tokens].tolist())
    return tok.decode(data[i : i + n_tokens].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", action="append", help="prompt text (can be given several times)")
    p.add_argument("--from_data", default=None, help="take a random snippet from this corpus' val set")
    p.add_argument("--prompt_tokens", type=int, default=24, help="snippet length for --from_data")
    p.add_argument("--ckpts", nargs="+", default=None, help="checkpoint paths (default: the 4 Spanish-phase ones)")
    p.add_argument("--include_phase1", action="store_true", help="also show the English-only checkpoints")
    p.add_argument("--a", default="english_wiki")
    p.add_argument("--b", default="spanish")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--max_new_tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--seed", type=int, default=None, help="seed for prompt choice and sampling")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(10**6)
    rng = random.Random(seed)
    ckpts = [(path, path) for path in args.ckpts] if args.ckpts else default_ckpts(args.include_phase1, args.a, args.b)
    missing = [path for _, path in ckpts if not os.path.exists(path)]
    if missing:
        print("skipping missing checkpoints:\n  " + "\n  ".join(missing))
        ckpts = [c for c in ckpts if c[1] not in missing]
    assert ckpts, "no checkpoints found"

    models = [(label, *load(path, args.device)) for label, path in ckpts]
    tok = models[0][2]

    if args.prompt:
        prompts = args.prompt
    elif args.from_data:
        prompts = [data_prompt(args.data_dir, args.from_data, tok, args.prompt_tokens, rng)]
    else:
        prompts = [rng.choice(PROMPTS["english"]), rng.choice(PROMPTS["spanish"])]

    print(f"seed {seed} (pass --seed {seed} to repeat)")
    for prompt in prompts:
        print("\n" + "=" * 100 + f"\nPROMPT: {prompt!r}\n" + "=" * 100)
        for label, model, tok, tags in models:
            ids = tok.encode(prompt)
            if tags:  # models trained with --domain_tags: guess the tag from which prompt list it is in
                lang = args.b if prompt in PROMPTS["spanish"] or args.from_data == args.b else args.a
                if lang in tags:
                    ids = [(50257 if tok.kind == "gpt2" else 256) + tags.index(lang)] + ids
            torch.manual_seed(seed)
            idx = torch.tensor([ids], dtype=torch.long, device=args.device)
            out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
            text = tok.decode(out[0, len(ids):].tolist())
            print(f"\n--- {label}\n{prompt}│{text}")


if __name__ == "__main__":
    main()
