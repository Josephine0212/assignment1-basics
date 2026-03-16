from __future__ import annotations

from collections import Counter, defaultdict
import regex as re


GPT2_PRETOKENIZER_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+|"""
    r""" ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def split_by_special_tokens(text: str, special_tokens: list[str]) -> list[tuple[bool, str]]:
    if not special_tokens:
        return [(False, text)]

    pattern = "|".join(
        sorted((re.escape(s) for s in special_tokens), key=len, reverse=True)
    )
    regex_obj = re.compile(pattern)

    parts = []
    last = 0
    for m in regex_obj.finditer(text):
        if m.start() > last:
            parts.append((False, text[last:m.start()]))
        parts.append((True, m.group(0)))
        last = m.end()
    if last < len(text):
        parts.append((False, text[last:]))
    return parts


def get_pairs(word: tuple[bytes, ...]) -> list[tuple[bytes, bytes]]:
    return [(word[i], word[i + 1]) for i in range(len(word) - 1)]


def merge_word(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    merged = []
    i = 0
    a, b = pair
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            merged.append(a + b)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def build_word_freqs(input_path: str, special_tokens: list[str]) -> Counter[tuple[bytes, ...]]:
    word_freqs: Counter[tuple[bytes, ...]] = Counter()

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    for is_special, piece in split_by_special_tokens(text, special_tokens):
        if is_special:
            continue

        pretokens = re.findall(GPT2_PRETOKENIZER_PATTERN, piece)
        for pretoken in pretokens:
            b = pretoken.encode("utf-8")
            if not b:
                continue
            word = tuple(bytes([x]) for x in b)
            word_freqs[word] += 1

    return word_freqs


def initialize_pair_stats(
    word_freqs: Counter[tuple[bytes, ...]],
) -> tuple[Counter[tuple[bytes, bytes]], dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]]:
    pair_freqs: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)

    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue
        for pair in get_pairs(word):
            pair_freqs[pair] += freq
            pair_to_words[pair].add(word)

    return pair_freqs, pair_to_words


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 初始 vocab: 256 个 byte + special tokens
    vocab = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for st in special_tokens:
        vocab[next_id] = st.encode("utf-8")
        next_id += 1

    num_merges = vocab_size - 256 - len(special_tokens)
    if num_merges <= 0:
        return vocab, []

    word_freqs = build_word_freqs(str(input_path), special_tokens)
    pair_freqs, pair_to_words = initialize_pair_stats(word_freqs)

    merges: list[tuple[bytes, bytes]] = []

    for _ in range(num_merges):
        if not pair_freqs:
            break

        # 频次最大；若并列，取 tuple 字典序更大的 pair
        best_pair = max(pair_freqs.items(), key=lambda x: (x[1], x[0]))[0]
        if pair_freqs[best_pair] <= 0:
            break

        merges.append(best_pair)
        vocab[next_id] = best_pair[0] + best_pair[1]
        next_id += 1

        affected_words = list(pair_to_words.get(best_pair, set()))
        if not affected_words:
            # 理论上不该发生，但为了稳妥保留
            pair_freqs.pop(best_pair, None)
            pair_to_words.pop(best_pair, None)
            continue

        # 先把 best_pair 从全局表里移除，后面会重建相关项
        pair_freqs.pop(best_pair, None)
        pair_to_words.pop(best_pair, None)

        for old_word in affected_words:
            old_freq = word_freqs.pop(old_word, 0)
            if old_freq == 0:
                continue

            old_pairs = get_pairs(old_word)
            for pair in old_pairs:
                pair_freqs[pair] -= old_freq
                if pair_freqs[pair] <= 0:
                    pair_freqs.pop(pair, None)
                word_set = pair_to_words.get(pair)
                if word_set is not None:
                    word_set.discard(old_word)
                    if not word_set:
                        pair_to_words.pop(pair, None)

            new_word = merge_word(old_word, best_pair)
            word_freqs[new_word] += old_freq

            new_pairs = get_pairs(new_word)
            for pair in new_pairs:
                pair_freqs[pair] += old_freq
                pair_to_words.setdefault(pair, set()).add(new_word)

    return vocab, merges