"""Stage 2: extract triples from every passage into the schema, resolve names, and score against gold.

Usage: uv run python scripts/extract.py --split dev --variant gliner
Variants: "gliner" (the model may only use entities GLiNER marked) and "llm-only".
"""

import argparse
import time
from collections import Counter
from dataclasses import asdict

import mlx.core as mx

from knowledge_graph_rag.corpus import Corpus
from knowledge_graph_rag.extract import (
    GLINER_ID,
    GLINER_REVISION,
    SYSTEM,
    gliner_entities,
    parse_json_list,
    triple_scores,
    user_prompt,
    validate,
)
from knowledge_graph_rag.io import CORPUS_DIR, RESULTS_DIR, read_json, versions, write_json
from knowledge_graph_rag.llm import LLM, MODEL_ID
from knowledge_graph_rag.resolve import PlantResolver, SupplierResolver

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--variant", default="gliner", choices=["gliner", "llm-only"])
args = ap.parse_args()

corpus = Corpus.from_json(read_json(CORPUS_DIR / f"{args.split}-corpus.json"))
sup = SupplierResolver({s.id: s.name for s in corpus.suppliers})
plants = PlantResolver(corpus.plants)

ents_path = RESULTS_DIR / "runs" / f"gliner-{args.split}.json"
t0 = time.perf_counter()
if args.variant == "gliner":
    from gliner import GLiNER

    model = GLiNER.from_pretrained(GLINER_ID, revision=GLINER_REVISION)
    entities = gliner_entities(model, corpus.passages)
    gliner_seconds = time.perf_counter() - t0
    del model
else:
    entities, gliner_seconds = None, 0.0

llm = LLM()
prompts = [user_prompt(p, entities[p.id] if entities else None) for p in corpus.passages]
raw = llm.batch(SYSTEM, prompts, max_tokens=400)

triples, issues = [], []
for p, text in zip(corpus.passages, raw, strict=True):
    kept, bad = validate(parse_json_list(text), p, sup, plants, entities[p.id] if entities else None)
    triples += kept
    issues += bad

scores = triple_scores(triples, corpus.gold_triples)
review = [i for i in issues if i["why"].startswith("supplier ")]
out = {
    "split": args.split,
    "variant": args.variant,
    "models": {"extraction": MODEL_ID, "entities": GLINER_ID if entities else None},
    "passages": len(corpus.passages),
    "scores": scores,
    "rejected": dict(Counter(i["why"] for i in issues)),
    "sent_to_review": len(review),
    "seconds": {"gliner": round(gliner_seconds, 1), "llm": round(llm.seconds, 1)},
    "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    "versions": versions(),
}
write_json(RESULTS_DIR / f"extraction-{args.split}-{args.variant}.json", out)
write_json(RESULTS_DIR / f"triples-{args.split}-{args.variant}.json", [asdict(t) for t in triples])
write_json(RESULTS_DIR / f"review-{args.split}-{args.variant}.json", review)
write_json(RESULTS_DIR / "runs" / f"raw-{args.split}-{args.variant}.json",
           {"raw": raw, "entities": entities, "issues": issues})
print({k: out[k] for k in ("variant", "rejected", "sent_to_review", "seconds", "peak_memory_gb")})
print({k: scores[k] for k in ("predicted", "gold", "correct", "precision", "recall", "f1")})
