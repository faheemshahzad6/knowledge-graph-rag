"""Stage 3: answer every question with vector search only and with the graph router, and grade.

Usage: uv run python scripts/run_qa.py --split test --variant gliner
"""

import argparse
import time

import mlx.core as mx

from knowledge_graph_rag.answer import (
    ANSWER_SYSTEM,
    ROUTER_SYSTEM,
    Resolvers,
    answer_prompt,
    documents_of,
    parse_plan,
    run_graph,
)
from knowledge_graph_rag.corpus import Corpus
from knowledge_graph_rag.grade import grade
from knowledge_graph_rag.graph import build_graph, node, query
from knowledge_graph_rag.io import CORPUS_DIR, RESULTS_DIR, read_json, versions, write_json
from knowledge_graph_rag.llm import LLM, MODEL_ID
from knowledge_graph_rag.questions import QTYPES
from knowledge_graph_rag.retrieve import EMBED_ID, VectorIndex
from knowledge_graph_rag.schema import Triple
from knowledge_graph_rag.stats import mcnemar_exact, wilson

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--variant", default="gliner")
ap.add_argument("--k", type=int, nargs="+", default=[8])
args = ap.parse_args()

EXPECTED_ROUTE = {"lookup": "graph", "list": "graph", "count": "graph", "two-hop": "graph",
                  "open": "text", "graph-then-text": "graph-then-text"}
K_MAIN, K_NARROW = args.k[0], 4

corpus = Corpus.from_json(read_json(CORPUS_DIR / f"{args.split}-corpus.json"))
questions = read_json(CORPUS_DIR / f"{args.split}-questions.json")
extracted = [Triple(**t) for t in read_json(RESULTS_DIR / f"triples-{args.split}-{args.variant}.json")]
graphs = {"graph-router": build_graph(extracted), "graph-router-gold-graph": build_graph(corpus.gold_triples)}
res = Resolvers(corpus)
t0 = time.perf_counter()
index = VectorIndex(corpus.passages)
embed_seconds = time.perf_counter() - t0
llm = LLM()
records = {q["id"]: {"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["gold"]}
           for q in questions}
seconds: dict[str, float] = {}

# Vector search only: the same answer model, given the top k passages.
for k in args.k:
    before = llm.seconds
    retrieved = {q["id"]: index.search(q["question"], k) for q in questions}
    answers = llm.batch(ANSWER_SYSTEM, [answer_prompt(q["question"], retrieved[q["id"]]) for q in questions])
    for q, a in zip(questions, answers, strict=True):
        records[q["id"]][f"vector-k{k}"] = {"answer": a, "passages": [p.id for p in retrieved[q["id"]]],
                                            **grade(q["answer_type"], q["gold"], a, res.supplier)}
    seconds[f"vector-k{k}"] = round(llm.seconds - before, 1)

before = llm.seconds
plans_raw = llm.batch(ROUTER_SYSTEM, [f"Q: {q['question']}" for q in questions], max_tokens=200)
seconds["router-plans"] = round(llm.seconds - before, 1)
plans = [parse_plan(t) for t in plans_raw]

for arm, g in graphs.items():
    before = llm.seconds
    pending = []  # graph-then-text questions waiting for the answer model
    for q, plan in zip(questions, plans, strict=True):
        rec = {"plan": plan, "route": plan["route"] if plan else "unparsed"}
        out = run_graph(plan, g, res) if plan and plan["route"] != "text" else None
        if out is None:
            # Text route, or a plan the graph cannot run: answer exactly as vector search does.
            rec.update(fallback=plan is not None and plan["route"] != "text",
                       answer=records[q["id"]][f"vector-k{K_MAIN}"]["answer"])
        elif plan["route"] == "graph":
            items = [res.display(out["find"], i) for i in out["found"]]
            agg = plan.get("aggregate", "list")
            rec["answer"] = "ANSWER: " + (str(len(items)) if agg == "count" else "; ".join(items) or "none")
            rec["path"] = {i: out["paths"].get(i, []) for i in out["found"]}
        else:
            allowed = documents_of(g, out["found"], corpus)
            if not allowed:
                rec.update(fallback=True, answer=records[q["id"]][f"vector-k{K_MAIN}"]["answer"])
            else:
                ctx = index.search(plan.get("ask") or q["question"], K_NARROW, allowed)
                rec.update(contracts=out["found"], passages=[p.id for p in ctx])
                pending.append((q, rec, answer_prompt(q["question"], ctx)))
        records[q["id"]][arm] = rec
    for (_, rec, _), a in zip(pending, llm.batch(ANSWER_SYSTEM, [p for _, _, p in pending]), strict=True):
        rec["answer"] = a
    for q in questions:
        rec = records[q["id"]][arm]
        rec.update(grade(q["answer_type"], q["gold"], rec["answer"], res.supplier))
    seconds[arm] = round(llm.seconds - before, 1)

# Was the plan itself right? Route as expected, and for graph questions the same result as the gold query.
gold_g = graphs["graph-router-gold-graph"]
for q, plan in zip(questions, plans, strict=True):
    r = records[q["id"]]
    r["route_ok"] = bool(plan) and plan["route"] == EXPECTED_ROUTE[q["type"]]
    if q["gold_query"] and r["route_ok"]:
        gq = q["gold_query"]
        want = query(gold_g, gq["find"], [node(a[0], a[1]) for a in gq["anchors"]])[0]
        got = run_graph(plan, gold_g, res)
        r["plan_ok"] = bool(got) and got["found"] == want and plan.get("aggregate", "list") == gq["aggregate"]

arms = [f"vector-k{k}" for k in args.k] + list(graphs)
summary = {}
for arm in arms:
    summary[arm] = {}
    for t in QTYPES + ["all"]:
        rs = [r for r in records.values() if t == "all" or r["type"] == t]
        k = sum(r[arm]["correct"] for r in rs)
        lo, hi = wilson(k, len(rs))
        row = {"n": len(rs), "correct": k, "accuracy": k / len(rs), "ci95": [lo, hi]}
        lists = [r[arm] for r in rs if "recall" in r[arm]]
        if lists:
            row["mean_recall"] = sum(x["recall"] for x in lists) / len(lists)
            row["mean_precision"] = sum(x["precision"] for x in lists) / len(lists)
        summary[arm][t] = row

rs = list(records.values())
b = sum(r["graph-router"]["correct"] and not r[f"vector-k{K_MAIN}"]["correct"] for r in rs)
c = sum(r[f"vector-k{K_MAIN}"]["correct"] and not r["graph-router"]["correct"] for r in rs)
out = {
    "split": args.split,
    "extraction_variant": args.variant,
    "models": {"answer_and_router": MODEL_ID, "embedding": EMBED_ID},
    "settings": {"k": args.k, "k_within_contract_documents": K_NARROW, "decoding": "greedy",
                 "thinking": "off"},
    "questions": len(questions),
    "passages": len(corpus.passages),
    "summary": summary,
    "router": {"route_ok": sum(r["route_ok"] for r in rs),
               "plan_ok_graph_questions": sum(r.get("plan_ok", False) for r in rs),
               "graph_questions": sum(1 for q in questions if q["gold_query"]),
               "fallbacks": sum(bool(r["graph-router"].get("fallback")) for r in rs),
               "unparsed": sum(p is None for p in plans)},
    "router_vs_vector": {"router_only_right": b, "vector_only_right": c, "mcnemar_p": mcnemar_exact(b, c)},
    "seconds": {**seconds, "embedding_index": round(embed_seconds, 1)},
    "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    "versions": versions(),
}
write_json(RESULTS_DIR / f"qa-{args.split}.json", out)
write_json(RESULTS_DIR / f"answers-{args.split}.json", list(records.values()))
for arm in arms:
    print(arm, {t: f"{summary[arm][t]['correct']}/{summary[arm][t]['n']}" for t in QTYPES + ["all"]})
print(out["router"], out["router_vs_vector"], out["seconds"], out["peak_memory_gb"])
