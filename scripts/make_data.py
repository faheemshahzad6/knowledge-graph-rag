"""Stage 1: generate the invented documents and the questions, for the dev and the test split."""

from knowledge_graph_rag.corpus import generate
from knowledge_graph_rag.io import CORPUS_DIR, write_json
from knowledge_graph_rag.questions import generate_questions

# The dev split is a separate, smaller corpus used to write prompts and pick the extraction variant.
SPLITS = {
    "dev": {"corpus_seed": 1, "question_seed": 2, "per_type": 5,
            "sizes": dict(n_suppliers=10, n_parts=16, n_plants=4, n_contracts=12, n_notes=10)},
    "test": {"corpus_seed": 7, "question_seed": 11, "per_type": 25, "sizes": {}},
}

for split, cfg in SPLITS.items():
    corpus = generate(cfg["corpus_seed"], **cfg["sizes"])
    questions = generate_questions(corpus, cfg["per_type"], cfg["question_seed"])
    write_json(CORPUS_DIR / f"{split}-corpus.json", corpus.to_json())
    write_json(CORPUS_DIR / f"{split}-questions.json", questions)
    print(f"{split}: {len(corpus.passages)} passages, {len(corpus.gold_triples)} gold triples, "
          f"{len(corpus.contracts)} contracts, {len(corpus.suppliers)} suppliers, {len(questions)} questions")
