from __future__ import annotations

from collections.abc import Iterable, Iterator
import regex as re

GPT2_PRETOKENIZER_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+|"""
    r""" ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.byte_to_id = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}

        self.special_tokens = special_tokens or []
        self.special_token_to_id = {
            s: self.byte_to_id[s.encode("utf-8")]
            for s in self.special_tokens
        }

        if self.special_tokens:
            pattern = "|".join(
                sorted((re.escape(s) for s in self.special_tokens), key=len, reverse=True)
            )
            self.special_pattern = re.compile(pattern)
        else:
            self.special_pattern = None

    def _split_by_special_tokens(self, text: str) -> list[tuple[bool, str]]:
        if self.special_pattern is None:
            return [(False, text)]

        parts = []
        last = 0
        for m in self.special_pattern.finditer(text):
            if m.start() > last:
                parts.append((False, text[last:m.start()]))
            parts.append((True, m.group(0)))
            last = m.end()
        if last < len(text):
            parts.append((False, text[last:]))
        return parts

    def _pretokenize(self, text: str) -> list[str]:
        return re.findall(GPT2_PRETOKENIZER_PATTERN, text)

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        token_bytes = pretoken.encode("utf-8")
        if len(token_bytes) == 0:
            return []

        parts = [bytes([b]) for b in token_bytes]

        while len(parts) >= 2:
            candidate_pairs = [
                (parts[i], parts[i + 1])
                for i in range(len(parts) - 1)
                if (parts[i], parts[i + 1]) in self.merge_ranks
            ]
            if not candidate_pairs:
                break

            best_pair = min(candidate_pairs, key=lambda p: self.merge_ranks[p])

            merged = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best_pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged

        return [self.byte_to_id[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        ids = []
        for is_special, piece in self._split_by_special_tokens(text):
            if is_special:
                ids.append(self.special_token_to_id[piece])
            else:
                for pretoken in self._pretokenize(piece):
                    ids.extend(self._encode_pretoken(pretoken))
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        try:
            return data.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return data.decode("utf-8", errors="replace")
        
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id