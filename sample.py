"""Generate text from a checkpoint:  python sample.py --ckpt out/phase1/ckpt.pt --prompt "Once upon a time" """

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--prompt", default="\n")
p.add_argument("--max_new_tokens", type=int, default=200)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=200)
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ckpt["config"]))
model.load_state_dict(ckpt["model"])
model.eval()
tok = Tokenizer(ckpt.get("tokenizer") or ("bytes" if ckpt["config"]["vocab_size"] < 50000 else "gpt2"))
idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
print(tok.decode(out[0].tolist()))
