"""
Download a corpus, tokenize it, and write data/<name>/{train,val}.bin plus meta.json.

Corpora (streamed from Hugging Face, only the first --max_tokens are kept):
  english      : roneneldan/TinyStories                 (simple English; small models learn it well)
  english_wiki : wikimedia/wikipedia 20231101.en        (English Wikipedia)
  spanish      : wikimedia/wikipedia 20231101.es        (Spanish Wikipedia)
  code         : codeparrot/codeparrot-clean-valid      (Python)

Examples:
  python prepare_data.py --corpus english_wiki --max_tokens 200_000_000
  python prepare_data.py --corpus spanish      --max_tokens 200_000_000
  python prepare_data.py --corpus mytext --text_file some.txt   # any local text file
"""

import argparse
import json
import os
import sys

import numpy as np

from tokenizer import Tokenizer

CORPORA = {
    "english": ("roneneldan/TinyStories", None, "text"),
    "english_wiki": ("wikimedia/wikipedia", "20231101.en", "text"),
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


def encode_batch(tok, docs):
    if tok.kind == "gpt2":
        seqs = tok.enc.encode_ordinary_batch(docs, num_threads=os.cpu_count() or 4)
    else:
        seqs = [tok.encode(d) for d in docs]
    out = []
    for s in seqs:
        out.append(np.asarray(s, dtype=tok.dtype))
        out.append(np.array([tok.eot], dtype=tok.dtype))
    return np.concatenate(out) if out else np.zeros(0, dtype=tok.dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, help=f"{' | '.join(CORPORA)} | any name with --text_file")
    p.add_argument("--text_file", default=None, help="use a local text file instead of downloading")
    p.add_argument("--tokenizer", default="gpt2", choices=["gpt2", "bytes"])
    p.add_argument("--max_tokens", type=int, default=20_000_000)
    p.add_argument("--val_fraction", type=float, default=0.02)
    p.add_argument("--out_dir", default="data")
    args = p.parse_args()

    if not args.text_file and args.corpus not in CORPORA:
        p.error(f"--corpus must be one of {list(CORPORA)} unless --text_file is given")

    tok = Tokenizer(args.tokenizer)
    chunks, n_tokens, n_docs, batch = [], 0, 0, []
    next_report = 10_000_000
    for doc in iter_documents(args):
        batch.append(doc)
        if len(batch) < 1000:
            continue
        arr = encode_batch(tok, batch)
        chunks.append(arr)
        n_tokens += len(arr)
        n_docs += len(batch)
        batch = []
        if n_tokens >= next_report:
            print(f"{n_docs:,} docs, {n_tokens:,} tokens")
            next_report += 10_000_000
        if n_tokens >= args.max_tokens:
            break
    if batch and n_tokens < args.max_tokens:
        arr = encode_batch(tok, batch)
        chunks.append(arr)
        n_tokens += len(arr)
        n_docs += len(batch)
    arr = np.concatenate(chunks)[: args.max_tokens]

    n_val = max(int(len(arr) * args.val_fraction), 4096)
    out = os.path.join(args.out_dir, args.corpus)
    os.makedirs(out, exist_ok=True)
    arr[:-n_val].tofile(os.path.join(out, "train.bin"))
    arr[-n_val:].tofile(os.path.join(out, "val.bin"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"tokenizer": args.tokenizer, "vocab_size": tok.vocab_size, "n_docs": n_docs,
                   "train_tokens": len(arr) - n_val, "val_tokens": n_val}, f, indent=2)
    print(f"wrote {out}: {len(arr) - n_val:,} train / {n_val:,} val tokens from {n_docs:,} docs")


if __name__ == "__main__":
    main()
    # Exit right away: when we stop reading a Hugging Face stream early, its download threads are
    # still alive and Python can crash while shutting them down ("PyGILState_Release ... finalizing"),
    # which would make the experiment scripts stop even though the data was written fine.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
