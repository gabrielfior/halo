"""Answer grading and the concise-reasoning prompt shared by the gate, the data generator and the eval."""

import re

CONCISE_RULES = (
    "Think efficiently: reason only as much as the problem needs. Do not restate the problem, do not re-check steps "
    "you are already sure of, and stop thinking as soon as you know the answer."
)
# Appended to the user turn: where the gate measured it and where self-distillation's teacher sees it.
HINT_SUFFIX = "\n\n" + CONCISE_RULES


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def normalize(ans: str) -> str:
    ans = ans.strip().strip("$").strip()
    ans = re.sub(r"\\text\{([^}]*)\}", r"\1", ans)
    for old, new in (
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("dfrac", "frac"),
        ("tfrac", "frac"),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
        ("\\%", ""),
        ("%", ""),
        (" ", ""),
    ):
        ans = ans.replace(old, new)
    ans = ans.rstrip(".")
    try:
        return repr(float(ans.replace(",", "")))
    except ValueError:
        return ans


def is_correct(response: str, gold: str) -> bool:
    boxed = last_boxed(response)
    if boxed is None:
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", response)
        boxed = numbers[-1] if numbers else None
    return boxed is not None and normalize(boxed) == normalize(gold)
