"""Grading of free-text answers against gold values. The same grader scores every system."""

import re

from .resolve import SupplierResolver, part_code

WORDS = {"zero": 0, "none": 0, "no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def final_answer(text: str) -> str:
    idx = text.rfind("ANSWER:")
    return text[idx + len("ANSWER:"):].strip() if idx >= 0 else text.strip()


def numbers(text: str) -> list[int]:
    found = [int(x) for x in re.findall(r"\b\d+\b", text)]
    found += [WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS and w not in ("no", "none")]
    return found


def _first_number(text: str) -> int | None:
    m = re.search(r"\b(\d+|" + "|".join(WORDS) + r")\b", text.lower())
    if not m:
        return None
    return int(m.group(1)) if m.group(1).isdigit() else WORDS[m.group(1)]


def supplier_items(text: str, resolver: SupplierResolver) -> tuple[set[str], int]:
    """Resolved supplier ids named in the answer, and how many named items could not be resolved."""
    cleaned = re.sub(r"\([^)]*\)", "", text)
    cleaned = re.sub(r"\b(FC|SA)-\d{4}-\d{3}\b|\b[A-Z]{2}-\d{3}\b", "", cleaned)
    ids, bad = set(), 0
    for chunk in re.split(r";|\n|\band\b", cleaned):
        chunk = chunk.strip(" .,:-*")
        if not chunk or chunk.lower() in ("none", "no supplier", "no suppliers"):
            continue
        m = resolver.resolve(chunk)
        if m.id:
            ids.add(m.id)
        else:
            bad += 1
    return ids, bad


def set_scores(pred: set[str], gold: set[str], extra_wrong: int = 0) -> dict:
    tp = len(pred & gold)
    n_pred = len(pred) + extra_wrong
    prec = tp / n_pred if n_pred else (1.0 if not gold else 0.0)
    rec = tp / len(gold) if gold else 1.0
    return {"correct": pred == gold and extra_wrong == 0, "precision": prec, "recall": rec}


def grade(answer_type: str, gold, answer_text: str, resolver: SupplierResolver) -> dict:
    ans = final_answer(answer_text)
    if answer_type == "supplier":
        ids, bad = supplier_items(ans, resolver)
        return set_scores(ids, set(gold), bad)
    if answer_type == "part":
        found = {part_code(m.group(0)) for m in re.finditer(r"\b[A-Z]{2}-\d{3}\b", ans.upper())}
        return set_scores(found, set(gold))
    if answer_type == "count":
        n = _first_number(ans)
        return {"correct": n == gold, "predicted": n}
    if answer_type in ("days", "months"):
        # Correct when the gold value is the only value of that kind in the answer.
        values = {30, 45, 60, 75, 90} if answer_type == "days" else {3, 6, 9, 12}
        named = set(numbers(ans)) & values
        return {"correct": named == {gold}, "predicted": sorted(named)}
    raise ValueError(answer_type)
