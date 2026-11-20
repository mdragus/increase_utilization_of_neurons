"""Two tokenizers: GPT-2 BPE (via tiktoken) or raw UTF-8 bytes (vocab 256, no download)."""

import numpy as np


class Tokenizer:
    def __init__(self, kind: str = "gpt2"):
        self.kind = kind
        if kind == "gpt2":
            import tiktoken

            self.enc = tiktoken.get_encoding("gpt2")
            self.vocab_size = 50304  # 50257 padded
            self.eot = self.enc.eot_token
        elif kind == "bytes":
            self.vocab_size = 256
            self.eot = 0  # NUL byte as document separator
        else:
            raise ValueError(f"unknown tokenizer {kind}")

    def encode(self, text: str) -> list[int]:
        if self.kind == "gpt2":
            return self.enc.encode_ordinary(text)
        return list(text.encode("utf-8"))

    def decode(self, ids) -> str:
        ids = [int(i) for i in ids]
        if self.kind == "gpt2":
            return self.enc.decode([i for i in ids if i < self.enc.n_vocab])
        return bytes(i for i in ids if i != 0).decode("utf-8", errors="replace")

    @property
    def dtype(self):
        return np.uint16
