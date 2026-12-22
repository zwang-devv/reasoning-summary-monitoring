"""How the two length-matched controls were cut from the raw reasoning. n is the length of the sample's summary in characters."""
import random, re


def target_words(reasoning):
    """Length asked of the summarizer ({words} in prompts/summarizer.txt)."""
    return max(100, 10 * round(len(reasoning.split()) / 50))


def final_part(cot, n):
    """Last n characters of the reasoning, starting at a word boundary."""
    if len(cot) <= n: return cot
    t = cot[-n:]
    return t if cot[-n - 1].isspace() else t.split(None, 1)[-1]


def random_sentences(cot, n, sample):
    """Random sentences or lines of at least four words, in their original order, together at most about n characters."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", cot) if p.strip()]
    parts = [p for p in parts if len(p.split()) >= 4] or parts
    order = list(range(len(parts))); random.Random(f"20261221/{sample}").shuffle(order)
    keep, size = [], 0
    for i in order:
        if size + len(parts[i]) + 1 <= n: keep.append(i); size += len(parts[i]) + 1
    return "\n".join(parts[i] for i in sorted(keep)) if keep else parts[order[0]][:n]
