"""The two ways of answering: vector search only, and the router with the graph beside vector search."""

import json
import re

import networkx as nx

from .corpus import Corpus, Passage
from .graph import node, query
from .resolve import PlantResolver, SupplierResolver, contract_id, part_code

ANSWER_SYSTEM = """You answer questions about a company's purchasing contracts using only the passages given.
A contract's supplier, its parts and its plant are often named in different passages of the same contract.
If the question asks for a list, give every item, separated by semicolons. Name suppliers by company name.
If it asks how many, give a number. Keep the answer short.
End with one line in the form: ANSWER: <answer>"""

ROUTER_SYSTEM = """You turn a question about purchasing contracts into a query plan. Reply with JSON only.
The graph holds contracts linked to their supplier, the parts they cover, and the plant they deliver to.
Fields:
- "route": "graph" for questions about which or how many contracts, suppliers, parts or plants are linked;
  "graph-then-text" when the question first needs a contract found by its links and then asks about a term
  written in that contract (payment terms, notice period and the like);
  "text" for questions about what a named contract says.
- "find": the entity type asked for: "contract", "supplier", "part" or "plant".
- "anchors": the named entities the answer must be linked to, each {"type": ..., "name": ...}.
- "aggregate": "list" or "count".
- "ask": for "graph-then-text", the question to ask of the contract's text.
Examples:
Q: Which parts does Ostrava Tools supply?
{"route": "graph", "find": "part", "anchors": [{"type": "supplier", "name": "Ostrava Tools"}], "aggregate": "list"}
Q: How many contracts deliver to the Lyon plant?
{"route": "graph", "find": "contract", "anchors": [{"type": "plant", "name": "Lyon"}], "aggregate": "count"}
Q: Which suppliers of EX-101 also supply the Lyon plant?
{"route": "graph", "find": "supplier", "anchors": [{"type": "part", "name": "EX-101"}, {"type": "plant", "name": "Lyon"}], "aggregate": "list"}
Q: What is the warranty period in FC-2023-900?
{"route": "text"}
Q: What warranty applies to the contract under which Ostrava Tools supplies EX-101 to Lyon?
{"route": "graph-then-text", "find": "contract", "anchors": [{"type": "supplier", "name": "Ostrava Tools"}, {"type": "part", "name": "EX-101"}, {"type": "plant", "name": "Lyon"}], "aggregate": "list", "ask": "What warranty applies?"}"""


def context_block(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.id}] {p.text}" for p in passages)


def answer_prompt(question: str, passages: list[Passage]) -> str:
    return f"Passages:\n{context_block(passages)}\n\nQuestion: {question}"


def parse_plan(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        plan = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return plan if isinstance(plan, dict) and plan.get("route") in ("graph", "graph-then-text", "text") else None


class Resolvers:
    def __init__(self, corpus: Corpus):
        self.supplier = SupplierResolver({s.id: s.name for s in corpus.suppliers})
        self.plant = PlantResolver(corpus.plants)
        self.names = {s.id: s.name for s in corpus.suppliers}

    def anchor(self, a: dict) -> str | None:
        kind, name = str(a.get("type", "")), str(a.get("name", ""))
        if kind == "contract":
            ident = contract_id(name)
        elif kind == "part":
            ident = part_code(name)
        elif kind == "plant":
            ident = self.plant.resolve(name)
        elif kind == "supplier":
            ident = self.supplier.resolve(name).id
        else:
            return None
        return node(kind, ident) if ident else None

    def display(self, kind: str, ident: str) -> str:
        if kind == "supplier":
            return self.names.get(ident, ident.removeprefix("unresolved:"))
        return ident


def run_graph(plan: dict, g: nx.MultiDiGraph, res: Resolvers) -> dict | None:
    """Run a graph plan. Returns None when the plan cannot be run, so the caller falls back to text."""
    find = plan.get("find")
    if find not in ("contract", "supplier", "part", "plant"):
        return None
    anchors = [res.anchor(a) for a in plan.get("anchors", []) if isinstance(a, dict)]
    if not anchors or any(a is None for a in anchors):
        return None
    found, paths = query(g, find, anchors)
    return {"find": find, "anchors": anchors, "found": found, "paths": paths}


def documents_of(g: nx.MultiDiGraph, contract_ids: list[str], corpus: Corpus) -> set[str]:
    """All passages of the documents that the graph's edges for these contracts were read from."""
    docs = set()
    for cid in contract_ids:
        n = node("contract", cid)
        if n in g:
            for _, _, d in g.out_edges(n, data=True):
                docs.add(d["passage_id"].split("#")[0])
    return {p.id for p in corpus.passages if p.doc in docs}
