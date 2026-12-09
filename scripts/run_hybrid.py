"""Stage 3b: a stronger text-only baseline, keyword (BM25) plus vector search fused, with the same model.

Added after the first test run showed that vector search alone misses exact contract numbers.
It also scores the graph router with this search on its text route, reusing these answers.
Usage: uv run python scripts/run_hybrid.py --split test
"""

import argparse

from knowledge_graph_rag.answer import ANSWER_SYSTEM, Resolvers, answer_prompt
from knowledge_graph_rag.corpus import Corpus
from knowledge_graph_rag.grade import grade
from knowledge_graph_rag.io import CORPUS_DIR, RESULTS_DIR, read_json, versions, write_json
from knowledge_graph_rag.llm import LLM
from knowledge_graph_rag.questions import QTYPES
from knowledge_graph_rag.retrieve import BM25, VectorIndex, hybrid_search
from knowledge_graph_rag.stats import mcnemar_exact, wilson

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--k", type=int, default=8)
args = ap.parse_args()

corpus = Corpus.from_json(read_json(CORPUS_DIR / f"{args.split}-corpus.json"))
questions = read_json(CORPUS_DIR / f"{args.split}-questions.json")
first = {r["id"]: r for r in read_json(RESULTS_DIR / f"answers-{args.split}.json")}
res = Resolvers(corpus)
index = VectorIndex(corpus.passages)
bm25 = BM25(corpus.passages)
llm = LLM()

retrieved = {q["id"]: hybrid_search(index, bm25, q["question"], args.k) for q in questions}
answers = llm.batch(ANSWER_SYSTEM, [answer_prompt(q["question"], retrieved[q["id"]]) for q in questions])
records = []
for q, a in zip(questions, answers, strict=True):
    r = first[q["id"]]
    hyb = {"answer": a, "passages": [p.id for p in retrieved[q["id"]]],
           **grade(q["answer_type"], q["gold"], a, res.supplier)}
    # The router's text route answered with this search instead of vector search alone.
    routed = hyb if r["graph-router"]["route"] == "text" or r["graph-router"].get("fallback") else r["graph-router"]
    records.append({"id": q["id"], "type": q["type"], f"hybrid-k{args.k}": hyb,
                    "graph-router-hybrid-text": {"correct": routed["correct"]}})

summary = {}
for arm in (f"hybrid-k{args.k}", "graph-router-hybrid-text"):
    summary[arm] = {}
    for t in QTYPES + ["all"]:
        rs = [r for r in records if t == "all" or r["type"] == t]
        k = sum(r[arm]["correct"] for r in rs)
        row = {"n": len(rs), "correct": k, "accuracy": k / len(rs), "ci95": list(wilson(k, len(rs)))}
        lists = [r[arm] for r in rs if "recall" in r[arm]]
        if lists:
            row["mean_recall"] = sum(x["recall"] for x in lists) / len(lists)
        summary[arm][t] = row
b = sum(r["graph-router-hybrid-text"]["correct"] and not r[f"hybrid-k{args.k}"]["correct"] for r in records)
c = sum(r[f"hybrid-k{args.k}"]["correct"] and not r["graph-router-hybrid-text"]["correct"] for r in records)
out = {"split": args.split, "settings": {"k": args.k, "fusion": "reciprocal rank, k=60, depth 50 each",
                                         "bm25": {"k1": 1.5, "b": 0.75}},
       "added_after_first_test_run": True, "summary": summary,
       "router_vs_hybrid": {"router_only_right": b, "hybrid_only_right": c, "mcnemar_p": mcnemar_exact(b, c)},
       "seconds": {f"hybrid-k{args.k}": round(llm.seconds, 1)}, "versions": versions()}
write_json(RESULTS_DIR / f"qa-{args.split}-hybrid.json", out)
write_json(RESULTS_DIR / f"answers-{args.split}-hybrid.json", records)
for arm in summary:
    print(arm, {t: f"{summary[arm][t]['correct']}/{summary[arm][t]['n']}" for t in QTYPES + ["all"]})
print(out["router_vs_hybrid"], out["seconds"])
