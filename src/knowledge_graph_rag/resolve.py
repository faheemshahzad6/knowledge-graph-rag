"""Entity resolution: map a name as written in a document to one record in the master data."""

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

# Legal forms compared without punctuation, so "s.r.o." and "s.r.o" are the same token.
LEGAL_TOKENS = {"gmbh", "sro", "ltd", "sa", "as", "sp", "z", "oo", "kft", "bv"}
PART_RE = re.compile(r"\b([A-Z]{2})[- ]?(\d{3})\b")
CONTRACT_RE = re.compile(r"\b(FC|SA)[- ](\d{4})[- ](\d{3})\b")


def normalise(name: str) -> str:
    tokens = [re.sub(r"[^a-z0-9]", "", t) for t in re.split(r"[\s,]+", name.lower().strip())]
    tokens = [t for t in tokens if t]
    while tokens and tokens[-1] in LEGAL_TOKENS:
        tokens.pop()
    return " ".join(tokens)


def part_code(text: str) -> str | None:
    m = PART_RE.search(text.upper())
    return f"{m.group(1)}-{m.group(2)}" if m else None


def contract_id(text: str) -> str | None:
    m = CONTRACT_RE.search(text.upper())
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


@dataclass
class Match:
    mention: str
    id: str | None  # None when not merged
    rule: str  # exact, short-name, fuzzy, ambiguous, uncertain, none
    candidates: list[str]
    score: float = 100.0


class SupplierResolver:
    """Rules first, then fuzzy matching; uncertain cases are returned unmerged for a person to review."""

    def __init__(self, master: dict[str, str], merge_at: float = 92.0, review_at: float = 80.0):
        self.master = master  # supplier id -> master name
        self.norm = {sid: normalise(n) for sid, n in master.items()}
        self.merge_at = merge_at
        self.review_at = review_at

    def resolve(self, mention: str) -> Match:
        n = normalise(mention)
        if not n:
            return Match(mention, None, "none", [])
        exact = [sid for sid, m in self.norm.items() if m == n]
        if len(exact) == 1:
            return Match(mention, exact[0], "exact", exact)
        # A name that is the start of exactly one master name, such as its first word.
        prefix = [sid for sid, m in self.norm.items() if m.split()[: len(n.split())] == n.split()]
        if len(prefix) == 1:
            return Match(mention, prefix[0], "short-name", prefix)
        if len(prefix) > 1:
            return Match(mention, None, "ambiguous", sorted(prefix))
        scored = sorted(((fuzz.ratio(n, m), sid) for sid, m in self.norm.items()), reverse=True)
        best, sid = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        if best >= self.merge_at and best - second >= 5:
            return Match(mention, sid, "fuzzy", [sid], best)
        if best >= self.review_at:
            return Match(mention, None, "uncertain", [s for sc, s in scored[:2]], best)
        return Match(mention, None, "none", [], best)


class PlantResolver:
    def __init__(self, plants: list[str]):
        self.plants = {p.lower(): p for p in plants}

    def resolve(self, mention: str) -> str | None:
        m = mention.lower()
        for key, plant in self.plants.items():
            if re.search(rf"\b{re.escape(key)}\b", m):
                return plant
        return None
