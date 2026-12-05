"""Train/eval overlap test for concise reasoning: flags a training prompt that copies or nearly copies an eval item.

A pair overlaps on: the same text after whitespace and case folding; one text containing the other; half of either
side's word 8-grams shared; any shared word 13-gram; or, below 8 words, a 0.8 character match ratio. An n-gram in three
or more rows of either side is template wording ([asy] preambles, IFEval's constraint phrases, a JSON-schema
preamble) and counts for neither. An n-gram overlap with the same numbers is a duplicate; with other numbers, a sibling.
"""

import re
from difflib import SequenceMatcher

NGRAM = 8
LONG_NGRAM = 13
NEAR_DUPLICATE = 0.5
SHORT_RATIO = 0.8
TEMPLATE_ROWS = 3
RULE = (
    f"exact, containment, >= {NEAR_DUPLICATE} of either side's word {NGRAM}-grams, any word {LONG_NGRAM}-gram, or a "
    f"{SHORT_RATIO} character ratio below {NGRAM} words; n-grams in >= {TEMPLATE_ROWS} rows of either side ignored; "
    "an n-gram overlap is a duplicate when both texts hold the same numbers, else a sibling"
)


def key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _numbers(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


def _templates(texts, n: int) -> set[tuple[str, ...]]:
    counts: dict[tuple, int] = {}
    for text in texts:
        for g in _ngrams(_words(text), n):
            counts[g] = counts.get(g, 0) + 1
    return {g for g, c in counts.items() if c >= TEMPLATE_ROWS}


class OverlapIndex:
    """Eval items indexed once against one training set; ``find`` returns (eval id, reason, "duplicate"|"sibling")
    for the first eval item a training text overlaps, or None."""

    def __init__(self, items: dict[str, str], training: list[str]):
        self.items = items
        self.keys = {key(t): i for i, t in items.items()}
        self.template = _templates(items.values(), NGRAM) | _templates(training, NGRAM)
        self.long_template = _templates(items.values(), LONG_NGRAM) | _templates(training, LONG_NGRAM)
        self.grams: dict[str, set] = {}
        self.index: dict[tuple, set[str]] = {}
        self.long_index: dict[tuple, set[str]] = {}
        self.short_index: dict[tuple, set[str]] = {}
        for item_id, text in items.items():
            words = _words(text)
            self.grams[item_id] = _ngrams(words, NGRAM) - self.template
            for g in self.grams[item_id]:
                self.index.setdefault(g, set()).add(item_id)
            for g in _ngrams(words, LONG_NGRAM) - self.long_template:
                self.long_index.setdefault(g, set()).add(item_id)
            for g in _ngrams(words, 3) if len(words) >= 3 else {tuple(words)}:
                self.short_index.setdefault(g, set()).add(item_id)

    def find(self, text: str) -> tuple[str, str, str] | None:
        k = key(text)
        if k in self.keys:
            return self.keys[k], "exact", "duplicate"
        words = _words(text)
        grams = _ngrams(words, NGRAM) - self.template
        hits: dict[str, int] = {}
        for g in grams:
            for item_id in self.index.get(g, ()):
                hits[item_id] = hits.get(item_id, 0) + 1
        found = None
        for item_id, shared in sorted(hits.items()):
            own = self.grams[item_id]
            if shared / len(grams) >= NEAR_DUPLICATE or (own and shared / len(own) >= NEAR_DUPLICATE):
                found = item_id, f"{NGRAM}-gram"
                break
        if found is None:
            for g in sorted(_ngrams(words, LONG_NGRAM) - self.long_template):
                if g in self.long_index:
                    found = min(self.long_index[g]), f"{LONG_NGRAM}-gram"
                    break
        if found:
            same = _numbers(text) == _numbers(self.items[found[0]])
            return found[0], found[1], "duplicate" if same else "sibling"
        candidates = set(hits)
        if len(words) < NGRAM:
            for g in _ngrams(words, 3) if len(words) >= 3 else {tuple(words)}:
                candidates |= self.short_index.get(g, set())
        for item_id in sorted(candidates):
            other = key(self.items[item_id])
            if min(len(k), len(other)) >= 40 and (k in other or other in k):
                return item_id, "containment", "duplicate"
            if len(words) < NGRAM and SequenceMatcher(None, k, other).ratio() >= SHORT_RATIO:
                same = _numbers(k) == _numbers(other)
                return item_id, "short-text ratio", "duplicate" if same else "sibling"
        return None
