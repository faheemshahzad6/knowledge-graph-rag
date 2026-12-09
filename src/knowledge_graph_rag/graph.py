"""The graph and the one query shape the router may ask for.

A query finds entities of one type that are connected to every anchor entity given. Contracts link
directly to their supplier, parts and plant; any other pair is connected when some contract links both.
"""

from collections import defaultdict

import networkx as nx

from .schema import RELATIONS, Triple


def node(kind: str, ident: str) -> str:
    return f"{kind}:{ident}"


def build_graph(triples: list[Triple]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for t in triples:
        s_type, o_type = RELATIONS[t.relation]
        s, o = node(s_type, t.subject), node(o_type, t.object)
        g.add_node(s, kind=s_type, ident=t.subject)
        g.add_node(o, kind=o_type, ident=t.object)
        g.add_edge(s, o, key=(t.relation, t.passage_id), relation=t.relation, passage_id=t.passage_id)
    return g


def _contracts_of(g: nx.MultiDiGraph, n: str) -> set[str]:
    if g.nodes[n]["kind"] == "contract":
        return {n}
    return {u for u, _ in g.in_edges(n)}


def _edges(g: nx.MultiDiGraph, a: str, b: str) -> list[dict]:
    out = []
    for u, v in ((a, b), (b, a)):
        if g.has_edge(u, v):
            for data in g.get_edge_data(u, v).values():
                out.append({"from": u, "relation": data["relation"], "to": v, "passage_id": data["passage_id"]})
    return out


def query(g: nx.MultiDiGraph, find: str, anchors: list[str]) -> tuple[list[str], dict[str, list[dict]]]:
    """Return the ids of entities of type `find` connected to every anchor node, with the edges used."""
    if not anchors or any(a not in g for a in anchors):
        return [], {}
    candidates = [n for n, d in g.nodes(data=True) if d["kind"] == find and n not in anchors]
    found: list[str] = []
    paths: dict[str, list[dict]] = defaultdict(list)
    for cand in candidates:
        ok = True
        used: list[dict] = []
        for a in anchors:
            if find == "contract":
                e = _edges(g, cand, a)
                if not e:
                    ok = False
                    break
                used += e
            else:
                shared = _contracts_of(g, cand) & _contracts_of(g, a)
                if not shared:
                    ok = False
                    break
                for c in sorted(shared):
                    used += _edges(g, c, cand) + _edges(g, c, a)
        if ok:
            ident = g.nodes[cand]["ident"]
            found.append(ident)
            paths[ident] = used
    return sorted(found), dict(paths)


def gold_query(triples: list[Triple], find: str, anchors: list[tuple[str, str]]) -> list[str]:
    g = build_graph(triples)
    return query(g, find, [node(k, i) for k, i in anchors])[0]
