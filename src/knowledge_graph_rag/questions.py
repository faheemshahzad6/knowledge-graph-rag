"""Seeded questions over a corpus, with gold answers computed from the gold graph."""

import random

from .corpus import Corpus
from .graph import gold_query

QTYPES = ["lookup", "list", "count", "two-hop", "open", "graph-then-text"]


def _plain(name: str) -> str:
    """Supplier name as a colleague would type it: without the legal form."""
    for legal in ["GmbH", "s.r.o.", "Ltd", "S.A.", "A.S.", "sp. z o.o.", "Kft.", "B.V."]:
        if name.endswith(" " + legal):
            return name[: -len(legal) - 1]
    return name


def generate_questions(corpus: Corpus, per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    gt = corpus.gold_triples
    sup = {s.id: s for s in corpus.suppliers}
    out: list[dict] = []

    def add(qtype: str, question: str, answer_type: str, gold, query: dict | None) -> None:
        out.append({"id": f"q{len(out) + 1:03d}", "type": qtype, "question": question,
                    "answer_type": answer_type, "gold": gold, "gold_query": query})

    contracts = list(corpus.contracts)
    parts = sorted(corpus.parts)

    for c in rng.sample(contracts, per_type):
        gold = gold_query(gt, "supplier", [("contract", c.id)])
        add("lookup", rng.choice([f"Which supplier is the counterparty to {c.id}?",
                                  f"Who is the supplier under contract {c.id}?"]),
            "supplier", gold, {"find": "supplier", "anchors": [["contract", c.id]], "aggregate": "list"})

    list_pool = []
    for p in parts:
        g = gold_query(gt, "supplier", [("part", p)])
        if len(g) >= 2:
            list_pool.append(("supplier", ("part", p), g))
    for s in corpus.suppliers:
        g = gold_query(gt, "part", [("supplier", s.id)])
        if len(g) >= 3:
            list_pool.append(("part", ("supplier", s.id), g))
    for find, anchor, g in rng.sample(list_pool, min(per_type, len(list_pool))):
        if find == "supplier":
            q = rng.choice([f"List every supplier that supplies the {corpus.parts[anchor[1]]} {anchor[1]}.",
                            f"Which suppliers do we buy part {anchor[1]} from? Give all of them."])
        else:
            q = rng.choice([f"Which parts does {_plain(sup[anchor[1]].name)} supply to us? List all of them.",
                            f"List every part covered by our contracts with {_plain(sup[anchor[1]].name)}."])
        add("list", q, find, g, {"find": find, "anchors": [list(anchor)], "aggregate": "list"})

    count_pool = []
    for plant in corpus.plants:
        count_pool.append(("supplier", ("plant", plant),
                           f"How many different suppliers deliver to the {plant} plant?"))
        count_pool.append(("part", ("plant", plant),
                           f"How many different parts are delivered to the {plant} plant under our contracts?"))
    for p in parts:
        count_pool.append(("contract", ("part", p), f"How many contracts cover part {p}?"))
    for find, anchor, q in rng.sample(count_pool, per_type):
        g = gold_query(gt, find, [anchor])
        add("count", q, "count", len(g), {"find": find, "anchors": [list(anchor)], "aggregate": "count"})

    hop_pool = []
    for p in parts:
        for plant in corpus.plants:
            g = gold_query(gt, "supplier", [("part", p), ("plant", plant)])
            all_sup = gold_query(gt, "supplier", [("part", p)])
            # Only pairs where the part has suppliers outside the answer, so the filter matters.
            if g and len(all_sup) > len(g):
                hop_pool.append((p, plant, g))
    for p, plant, g in rng.sample(hop_pool, min(per_type, len(hop_pool))):
        q = rng.choice([f"Which of our suppliers of {p} also deliver to the {plant} plant?",
                        f"Of the suppliers of the {corpus.parts[p]} {p}, which ones supply the {plant} plant?"])
        add("two-hop", q, "supplier", g,
            {"find": "supplier", "anchors": [["part", p], ["plant", plant]], "aggregate": "list"})

    for c in rng.sample(contracts, per_type):
        if rng.random() < 0.5:
            add("open", f"What are the payment terms of {c.id}?", "days", c.payment_days, None)
        else:
            add("open", f"What notice period applies to {c.id}?", "months", c.notice_months, None)

    hyb_pool = []
    for c in contracts:
        for p in c.parts:
            anchors = [("supplier", c.supplier), ("part", p), ("plant", c.plant)]
            if gold_query(gt, "contract", anchors) == [c.id]:
                hyb_pool.append((c, p))
    for c, p in rng.sample(hyb_pool, per_type):
        name = _plain(sup[c.supplier].name)
        if rng.random() < 0.5:
            q = (f"What payment terms apply to the contract under which {name} supplies {p} "
                 f"to the {c.plant} plant?")
            add("graph-then-text", q, "days", c.payment_days, None)
        else:
            q = f"What is the notice period of our contract with {name} for {p} delivered to {c.plant}?"
            add("graph-then-text", q, "months", c.notice_months, None)
    return out
