"""Stage 2b: measure name resolution against the master records.

Two sets: the supplier names as written in the test documents, and a seeded stress set of harder
variants (one typing error, a shared first word, a name not in the master records).
"""

import random
from collections import Counter

from knowledge_graph_rag.corpus import Corpus
from knowledge_graph_rag.io import CORPUS_DIR, RESULTS_DIR, read_json, write_json
from knowledge_graph_rag.resolve import SupplierResolver, normalise


def typo(rng: random.Random, name: str) -> str:
    words = name.split()
    i = rng.randrange(len(words[0]) - 1) + 1  # keep the first letter, as people usually do
    w = words[0]
    op = rng.choice(["drop", "swap", "double"])
    if op == "drop":
        w = w[:i] + w[i + 1:]
    elif op == "swap" and i < len(w) - 1:
        w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
    else:
        w = w[:i] + w[i] + w[i:]
    return " ".join([w] + words[1:])


def outcome(m, gold: str | None) -> str:
    if m.id is None:
        return "sent to review" if m.rule in ("ambiguous", "uncertain") else "left unmatched"
    return "merged correctly" if m.id == gold else "merged wrongly"


corpus = Corpus.from_json(read_json(CORPUS_DIR / "test-corpus.json"))
master = {s.id: s.name for s in corpus.suppliers}
res = SupplierResolver(master)
rng = random.Random(5)

doc_rows = [{"text": m["text"], "gold": m["supplier"]} for m in corpus.gold_mentions]
stress = []
for s in corpus.suppliers:
    stress.append({"kind": "typing error", "text": typo(rng, s.name), "gold": s.id})
firsts = Counter(normalise(s.name).split()[0] for s in corpus.suppliers)
for first, n in firsts.items():
    if n > 1:
        stress.append({"kind": "shared first word", "text": first.capitalize(), "gold": None})
for _ in range(10):
    stress.append({"kind": "not in master records", "text": f"Nordic {rng.choice(['Tools', 'Alloys', 'Valves'])} "
                   f"{rng.randint(10, 99)}", "gold": None})

out = {"master_records": len(master), "documents": {}, "stress": {}}
doc_out = Counter(outcome(res.resolve(r["text"]), r["gold"]) for r in doc_rows)
out["documents"] = {"mentions": len(doc_rows), **doc_out}
for kind in ["typing error", "shared first word", "not in master records"]:
    rows = [r for r in stress if r["kind"] == kind]
    out["stress"][kind] = {"names": len(rows), **Counter(outcome(res.resolve(r["text"]), r["gold"]) for r in rows)}
out["stress_examples"] = [{**r, "result": outcome(res.resolve(r["text"]), r["gold"])} for r in stress]
write_json(RESULTS_DIR / "resolution-test.json", out)
print({k: v for k, v in out.items() if k != "stress_examples"})
