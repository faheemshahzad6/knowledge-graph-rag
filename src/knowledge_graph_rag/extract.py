"""Extraction: GLiNER marks entity spans, the language model proposes triples in the schema only,
and every triple is checked against the schema and resolved to master records before it is kept."""

import json
import re

from .corpus import Passage
from .resolve import PlantResolver, SupplierResolver, contract_id, part_code
from .schema import RELATIONS, Triple

GLINER_ID = "urchade/gliner_medium-v2.1"
GLINER_REVISION = "40ec419335d09393f298636f471328b722c6da9e"
GLINER_LABELS = {"contract number": "contract", "company": "supplier", "part number": "part", "city": "plant"}

SYSTEM = """You extract facts from procurement documents into a fixed schema.
Relations allowed, and nothing else:
- WITH_SUPPLIER: a contract and the supplier company that is party to it.
- COVERS_PART: a contract and a part (item) that the contract covers.
- DELIVERS_TO: a contract and the buyer's plant (city) that goods under it are delivered to.
Only record a relation that the passage states as part of a contract. Quotations, audits, requests,
tenders and meetings do not create relations. Copy each value exactly as written in the passage.
Reply with a JSON list only, for example:
[{"contract": "FC-2024-001", "relation": "COVERS_PART", "object": "BR-123"}]
Reply [] when the passage states no such relation."""


def gliner_entities(model, passages: list[Passage], threshold: float = 0.4) -> dict[str, list[dict]]:
    out = {}
    batches = model.inference([p.text for p in passages], list(GLINER_LABELS), threshold=threshold)
    for p, ents in zip(passages, batches, strict=True):
        out[p.id] = [{"text": e["text"], "type": GLINER_LABELS[e["label"]], "score": round(float(e["score"]), 3)}
                     for e in ents]
    return out


def user_prompt(p: Passage, entities: list[dict] | None) -> str:
    s = f"Passage:\n{p.text}\n"
    if entities is not None:
        listed = "; ".join(f"{e['text']} ({e['type']})" for e in entities) or "none"
        s += f"\nEntities marked in this passage: {listed}\nUse only these entities as values.\n"
    return s


def parse_json_list(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def validate(raw: list[dict], p: Passage, sup: SupplierResolver, plants: PlantResolver,
             entities: list[dict] | None) -> tuple[list[Triple], list[dict]]:
    """Keep only triples that fit the schema and resolve; return them and the rejected or review items."""
    kept: list[Triple] = []
    issues: list[dict] = []
    text_l = p.text.lower()
    for d in raw:
        rel = str(d.get("relation", "")).strip().upper()
        subj, obj = str(d.get("contract", "")), str(d.get("object", ""))
        if rel not in RELATIONS:
            issues.append({"passage_id": p.id, "item": d, "why": "relation not in schema"})
            continue
        cid = contract_id(subj)
        if not cid or cid.lower() not in text_l:
            issues.append({"passage_id": p.id, "item": d, "why": "contract not in passage"})
            continue
        if obj.lower() not in text_l:
            issues.append({"passage_id": p.id, "item": d, "why": "value not copied from passage"})
            continue
        if entities is not None and not any(obj.lower() in e["text"].lower() or e["text"].lower() in obj.lower()
                                            for e in entities):
            issues.append({"passage_id": p.id, "item": d, "why": "value not among marked entities"})
            continue
        o_type = RELATIONS[rel][1]
        if o_type == "part":
            oid = part_code(obj)
        elif o_type == "plant":
            oid = plants.resolve(obj)
        else:
            m = sup.resolve(obj)
            oid = m.id
            if oid is None:
                # Not merged: kept as its own node and listed for a person to confirm.
                issues.append({"passage_id": p.id, "item": d, "why": f"supplier {m.rule}",
                               "candidates": m.candidates})
                oid = f"unresolved:{obj}"
        if not oid:
            issues.append({"passage_id": p.id, "item": d, "why": f"{o_type} not recognised"})
            continue
        kept.append(Triple(cid, rel, oid, p.id))
    return kept, issues


def triple_scores(pred: list[Triple], gold: list[Triple]) -> dict:
    ps, gs = {t.key() for t in pred}, {t.key() for t in gold}
    tp = len(ps & gs)
    prec = tp / len(ps) if ps else 0.0
    rec = tp / len(gs) if gs else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    by_rel = {}
    for r in RELATIONS:
        pr, gr = {k for k in ps if k[1] == r}, {k for k in gs if k[1] == r}
        by_rel[r] = {"predicted": len(pr), "gold": len(gr), "correct": len(pr & gr)}
    return {"predicted": len(ps), "gold": len(gs), "correct": tp, "precision": prec, "recall": rec, "f1": f1,
            "by_relation": by_rel}
