"""Fixed whitespace tokenizer. Every token is a word separated by single spaces."""

from __future__ import annotations

from .graphs import NODE_NAMES

SPECIAL = ["<pad>", "<bos>"]
KEYWORDS = ["GRAPH", "QUERY", "CANDIDATES", "HINT", "TRACE", "ANSWER", "END", "SOLVE", "QUICK"]
SYMBOLS = [";", "=", "|", "-", "X", "Y"]
NUMBERS = [str(i) for i in range(100)]
VOCAB = SPECIAL + KEYWORDS + SYMBOLS + list(NODE_NAMES) + NUMBERS


class Tokenizer:
    def __init__(self) -> None:
        self.itos = list(VOCAB)
        if len(set(self.itos)) != len(self.itos):
            raise ValueError("duplicate tokens in vocabulary")
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.end_id = self.stoi["END"]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = [self.stoi[t] for t in text.split()]
        return [self.bos_id] + ids if add_bos else ids

    def decode(self, ids) -> str:
        return " ".join(self.itos[i] for i in ids if i not in (self.pad_id, self.bos_id))

    def id(self, token: str) -> int:
        return self.stoi[token]
