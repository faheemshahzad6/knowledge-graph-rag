"""Stage 4: write the README tables from the results files, between the markers."""

import re

from knowledge_graph_rag.io import RESULTS_DIR, ROOT, read_json

LABELS = {"lookup": "Look up one relation", "list": "Complete list", "count": "Count",
          "two-hop": "Two relations combined", "open": "What a named contract says",
          "graph-then-text": "Find the contract by its links, then read it", "all": "All questions"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def qa_table(split: str) -> str:
    d = read_json(RESULTS_DIR / f"qa-{split}.json")
    h = read_json(RESULTS_DIR / f"qa-{split}-hybrid.json")
    s, hs = d["summary"], h["summary"]
    rows = ["| Question type | Questions | Vector search only | Keyword and vector search | Graph router "
            "| Graph router, perfect graph |",
            "|---|---:|---:|---:|---:|---:|"]
    for t, label in LABELS.items():
        cells = [s["vector-k8"][t], hs["hybrid-k8"][t], s["graph-router"][t], s["graph-router-gold-graph"][t]]
        rows.append(f"| {label} | {cells[0]['n']} | "
                    + " | ".join(f"{pct(c['accuracy'])} ({c['correct']})" for c in cells) + " |")
    ci = {name: arm["all"]["ci95"] for name, arm in [("vector search only", s["vector-k8"]),
                                                       ("keyword and vector search", hs["hybrid-k8"]),
                                                       ("graph router", s["graph-router"])]}
    r, m, mh = d["router"], d["router_vs_vector"], h["router_vs_hybrid"]
    rt = hs["graph-router-hybrid-text"]["all"]
    rows += ["", "95% intervals for all questions: " + "; ".join(
        f"{name} {pct(lo)} to {pct(hi)}" for name, (lo, hi) in ci.items()) + ".",
        "",
        f"Against vector search only, the router was right and the baseline wrong on {m['router_only_right']} "
        f"questions, and the reverse on {m['vector_only_right']} (exact McNemar test, p = {m['mcnemar_p']:.2g}). "
        f"Against keyword and vector search: {mh['router_only_right']} and {mh['hybrid_only_right']} "
        f"(p = {mh['mcnemar_p']:.2g}). The router chose the expected route for {r['route_ok']} of "
        f"{d['questions']} questions and wrote a query with the right result for "
        f"{r['plan_ok_graph_questions']} of {r['graph_questions']} graph questions.",
        "",
        "The keyword and vector baseline was added after the first test run showed that vector search alone "
        "misses exact contract numbers. With it on the router's text route, the router answers "
        f"{pct(rt['accuracy'])} ({rt['correct']} of {rt['n']}) of all questions."]
    for t in ("list", "two-hop"):
        rows += ["", f"{LABELS[t]}: on average vector search only named {pct(s['vector-k8'][t]['mean_recall'])} "
                 f"of the right items, keyword and vector search {pct(hs['hybrid-k8'][t]['mean_recall'])}, the graph "
                 f"router {pct(s['graph-router'][t]['mean_recall'])}."]
    return "\n".join(rows)


def extraction_table() -> str:
    rows = ["| Split | Variant | Passages | Gold relations | Relations kept | Correct | Precision | Recall |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for split, variant in [("dev", "llm-only"), ("dev", "gliner"), ("test", "llm-only")]:
        p = RESULTS_DIR / f"extraction-{split}-{variant}.json"
        if not p.exists():
            continue
        d = read_json(p)
        sc = d["scores"]
        name = "Language model only" if variant == "llm-only" else "Language model limited to GLiNER entities"
        rows.append(f"| {split} | {name} | {d['passages']} | {sc['gold']} | {sc['predicted']} | {sc['correct']} | "
                    f"{pct(sc['precision'])} | {pct(sc['recall'])} |")
    return "\n".join(rows)


def resolution_table() -> str:
    d = read_json(RESULTS_DIR / "resolution-test.json")
    cols = ["merged correctly", "merged wrongly", "sent to review", "left unmatched"]
    rows = ["| Names | Count | " + " | ".join(c.capitalize() for c in cols) + " |",
            "|---|---:|" + "---:|" * len(cols)]
    doc = d["documents"]
    rows.append(f"| Supplier names as written in the test documents | {doc['mentions']} | "
                + " | ".join(str(doc.get(c, 0)) for c in cols) + " |")
    for kind, v in d["stress"].items():
        rows.append(f"| Stress set: {kind} | {v['names']} | " + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
    return "\n".join(rows)


def timing_table() -> str:
    t = read_json(RESULTS_DIR / "qa-test.json")
    e = read_json(RESULTS_DIR / "extraction-test-llm-only.json")
    h = read_json(RESULTS_DIR / "qa-test-hybrid.json")
    s = t["seconds"]
    rows = ["| Stage (test split) | Calls to the language model | Wall-clock time |", "|---|---:|---:|",
            f"| Extraction of relations | {e['passages']} | {e['seconds']['llm'] / 60:.1f} min |",
            f"| Vector search answers | {t['questions']} | {s['vector-k8'] / 60:.1f} min |",
            f"| Keyword and vector search answers | {t['questions']} | {h['seconds']['hybrid-k8'] / 60:.1f} min |",
            f"| Router query plans | {t['questions']} | {s['router-plans'] / 60:.1f} min |",
            f"| Answers read from contract text after the graph step (questions of that type) | "
            f"{t['summary']['graph-router']['graph-then-text']['n']} | {s['graph-router'] / 60:.1f} min |",
            "",
            f"Peak memory of the language model: {max(t['peak_memory_gb'], e['peak_memory_gb'])} GB."]
    return "\n".join(rows)


readme = (ROOT / "README.md").read_text()
for name, fn in [("qa", lambda: qa_table("test")), ("extraction", extraction_table),
                 ("resolution", resolution_table), ("timing", timing_table)]:
    block = f"<!-- {name}:start -->\n{fn()}\n<!-- {name}:end -->"
    readme = re.sub(rf"<!-- {name}:start -->.*?<!-- {name}:end -->", lambda _, b=block: b, readme, flags=re.DOTALL)
(ROOT / "README.md").write_text(readme)
print("README tables updated")
