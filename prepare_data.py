"""
Download a corpus, tokenize it, and write data/<name>/{train,val}.bin plus meta.json.

Corpora (streamed from Hugging Face, only the first --max_tokens are kept):
  english : roneneldan/TinyStories   (simple English; small models learn it well)
  spanish : wikimedia/wikipedia 20231101.es
  code    : codeparrot/codeparrot-clean-valid (Python)

Examples:
  python prepare_data.py --corpus english --max_tokens 20_000_000
  python prepare_data.py --corpus code    --max_tokens 20_000_000
  python prepare_data.py --corpus mytext --text_file some.txt   # any local text file
"""

import argparse
import json
import os

import numpy as np

from tokenizer import Tokenizer

CORPORA = {
    "english": ("roneneldan/TinyStories", None, "text"),
    "spanish": ("wikimedia/wikipedia", "20231101.es", "text"),
    "code": ("codeparrot/codeparrot-clean-valid", None, "content"),
}


def iter_documents(args):
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            text = f.read()
        # split on blank lines so we get many "documents"
        for doc in text.split("\n\n"):
            if doc.strip():
                yield doc
        return
    from datasets import load_dataset

    name, cfg, field = CORPORA[args.corpus]
    ds = load_dataset(name, cfg, split="train", streaming=True)
    for ex in ds:
        yield ex[field]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, help="english | spanish | code | any name with --text_file")
    p.add_argument("--text_file", default=None, help="use a local text file instead of downloading")
    p.add_argument("--tokenizer", default="gpt2", choices=["gpt2", "bytes"])
    p.add_argument("--max_tokens", type=int, default=20_000_000)
    p.add_argument("--val_fraction", type=float, default=0.02)
    p.add_argument("--out_dir", default="data")
    args = p.parse_args()

    if not args.text_file and args.corpus not in CORPORA:
        p.error(f"--corpus must be one of {list(CORPORA)} unless --text_file is given")

    tok = Tokenizer(args.tokenizer)
    ids: list[int] = []
    n_docs = 0
    for doc in iter_documents(args):
        ids.extend(tok.encode(doc))
        ids.append(tok.eot)
        n_docs += 1
        if n_docs % 5000 == 0:
            print(f"{n_docs} docs, {len(ids):,} tokens")
        if len(ids) >= args.max_tokens:
            break
    ids = ids[: args.max_tokens]

    arr = np.array(ids, dtype=tok.dtype)
    n_val = max(int(len(arr) * args.val_fraction), 4096)
    out = os.path.join(args.out_dir, args.corpus)
    os.makedirs(out, exist_ok=True)
    arr[:-n_val].tofile(os.path.join(out, "train.bin"))
    arr[-n_val:].tofile(os.path.join(out, "val.bin"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"tokenizer": args.tokenizer, "vocab_size": tok.vocab_size, "n_docs": n_docs,
                   "train_tokens": len(arr) - n_val, "val_tokens": n_val}, f, indent=2)
    print(f"wrote {out}: {len(arr) - n_val:,} train / {n_val:,} val tokens from {n_docs} docs")


if __name__ == "__main__":
    main()
