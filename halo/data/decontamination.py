"""Train/eval decontamination: flags a training prompt that copies or nearly copies an eval item (``RULE``): the same
text after whitespace and case folding, containment, shared word n-grams, or a close character match below 8 words.
An n-gram in three or more rows of either side is template wording and counts for neither side. An n-gram overlap
with the same numbers is a duplicate; with other numbers, a sibling (the same problem shape, other values)."""

import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

logger = logging.getLogger(__name__)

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


def _key(text: str) -> str:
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
        self.keys = {_key(t): i for i, t in items.items()}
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
        k = _key(text)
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
            other = _key(self.items[item_id])
            if min(len(k), len(other)) >= 40 and (k in other or other in k):
                return item_id, "containment", "duplicate"
            if len(words) < NGRAM and SequenceMatcher(None, k, other).ratio() >= SHORT_RATIO:
                same = _numbers(k) == _numbers(other)
                return item_id, "short-text ratio", "duplicate" if same else "sibling"
        return None


def prompt_texts(path: str | Path) -> dict[str, str]:
    """``<id>#<source>`` -> prompt text for each row of a JSONL file. A row holds its prompt as ``problem``, ``prompt``
    (text or chat messages) or ``messages``, where the first user message counts; a row without ``id`` is keyed by its
    line number. Raises ``ValueError`` on a row with no prompt."""
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        text = row.get("problem") or row.get("prompt") or row.get("messages")
        if isinstance(text, list):
            text = next(m["content"] for m in text if m["role"] == "user")
        if not text:
            raise ValueError(f"{path}, line {n + 1}: no problem, prompt or messages field to read the prompt from")
        out[f"{row.get('id', n)}#{row.get('source', '')}"] = text
    return out


def build_overlap_report(training: dict[str, dict[str, str]], evals: dict[str, dict[str, str]]) -> dict:
    """Every training text that overlaps an eval item, for each pair of a named training set and a named eval set
    (each id -> text). ``flagged["<training> vs <eval>"]`` lists the training id, the eval id, the reason and the
    kind (``duplicate`` or ``sibling``) with both texts cut to 300 characters."""
    report = {"rule": RULE, "training_rows": {n: len(t) for n, t in training.items()}, "eval_items": {}, "flagged": {}}
    for eval_name, items in evals.items():
        report["eval_items"][eval_name] = len(items)
        for train_name, texts in training.items():
            index = OverlapIndex(items, list(texts.values()))
            flagged = []
            for train_id, text in texts.items():
                found = index.find(text)
                if found:
                    flagged.append(
                        {
                            "train_id": train_id,
                            "eval_id": found[0],
                            "reason": found[1],
                            "kind": found[2],
                            "train_text": text[:300],
                            "eval_text": items[found[0]][:300],
                        }
                    )
            report["flagged"][f"{train_name} vs {eval_name}"] = flagged
            kinds = {k: sum(f["kind"] == k for f in flagged) for k in ("duplicate", "sibling")}
            logger.info("%s vs %s: %s", train_name, eval_name, kinds)
    return report


def run_overlap_check(training_paths: dict[str, str], eval_paths: dict[str, str], output_path: str) -> dict:
    """Read each named JSONL file (``prompt_texts``), write ``build_overlap_report``'s report to ``output_path`` as
    JSON and return it."""
    report = build_overlap_report(
        {name: prompt_texts(path) for name, path in training_paths.items()},
        {name: prompt_texts(path) for name, path in eval_paths.items()},
    )
    Path(output_path).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
