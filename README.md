# Knowledge graph beside vector search

Built and measured by [Coreferent](https://www.coreferent.com): how often a knowledge graph router answers questions about links, lists and counts exactly, against vector search. Write-up: [coreferent.com/work/knowledge-graph-rag](https://www.coreferent.com/work/knowledge-graph-rag). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository measures a knowledge graph used beside vector search for questions about company documents. A language model reads invented purchasing contracts, records who supplies which part to which plant in a graph with a fixed schema, and a router sends each question to a graph query, to text search, or to both. On 150 held-out questions, the graph router answered 92.7% exactly right (139 questions), against 29.3% (44) for vector search alone and 37.3% (56) for keyword and vector search together, all with the same open model, Qwen3 8B. The gap is in lists, counts and questions that combine two relations: for complete lists both text baselines answered 0 of 25 right and the router 22 of 25. On questions about what a named contract says, the graph adds nothing, and the router hands them to text search. The documents are invented by a seeded program, so this is a controlled test of the method, not a result on real contracts.

## Results

Test split: 150 questions, 25 of each of six types, over 153 passages of invented purchasing documents (34 contracts, 22 suppliers, 36 parts, 6 plants). Each cell is the share of questions answered exactly right, with the count in brackets. The same open model, Qwen3 8B in 4-bit form, answers in every column.

<!-- qa:start -->
| Question type | Questions | Vector search only | Keyword and vector search | Graph router | Graph router, perfect graph |
|---|---:|---:|---:|---:|---:|
| Look up one relation | 25 | 44.0% (11) | 68.0% (17) | 96.0% (24) | 100.0% (25) |
| Complete list | 25 | 0.0% (0) | 0.0% (0) | 88.0% (22) | 100.0% (25) |
| Count | 25 | 52.0% (13) | 64.0% (16) | 100.0% (25) | 100.0% (25) |
| Two relations combined | 25 | 0.0% (0) | 4.0% (1) | 96.0% (24) | 100.0% (25) |
| What a named contract says | 25 | 76.0% (19) | 84.0% (21) | 76.0% (19) | 76.0% (19) |
| Find the contract by its links, then read it | 25 | 4.0% (1) | 4.0% (1) | 100.0% (25) | 100.0% (25) |
| All questions | 150 | 29.3% (44) | 37.3% (56) | 92.7% (139) | 96.0% (144) |

95% intervals for all questions: vector search only 22.6% to 37.1%; keyword and vector search 30.0% to 45.3%; graph router 87.3% to 95.9%.

Against vector search only, the router was right and the baseline wrong on 95 questions, and the reverse on 0 (exact McNemar test, p = 5e-29). Against keyword and vector search: 85 and 0 (p = 5.2e-26). The router chose the expected route for 150 of 150 questions and wrote a query with the right result for 100 of 100 graph questions.

The keyword and vector baseline was added after the first test run showed that vector search alone misses exact contract numbers. With it on the router's text route, the router answers 94.0% (141 of 150) of all questions.

Complete list: on average vector search only named 8.9% of the right items, keyword and vector search 8.4%, the graph router 96.1%.

Two relations combined: on average vector search only named 38.0% of the right items, keyword and vector search 22.0%, the graph router 99.0%.
<!-- qa:end -->

"Vector search only" gives the model the 8 passages closest in meaning to the question. "Graph router" lets the model turn the question into a graph query, and answers from the graph built by extraction. "Perfect graph" runs the same router queries on the graph the generator wrote, so it shows what is lost in extraction.

### Extraction of relations into the schema

<!-- extraction:start -->
| Split | Variant | Passages | Gold relations | Relations kept | Correct | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | Language model only | 52 | 68 | 68 | 68 | 100.0% | 100.0% |
| dev | Language model limited to GLiNER entities | 52 | 68 | 73 | 68 | 93.2% | 100.0% |
| test | Language model only | 153 | 205 | 204 | 204 | 100.0% | 99.5% |
<!-- extraction:end -->

The variant was chosen on the dev split, which is a separate, smaller set of documents made with a different seed. The test split was run once, with the chosen variant.

### Name resolution against the master records

<!-- resolution:start -->
| Names | Count | Merged correctly | Merged wrongly | Sent to review | Left unmatched |
|---|---:|---:|---:|---:|---:|
| Supplier names as written in the test documents | 64 | 64 | 0 | 0 | 0 |
| Stress set: typing error | 22 | 21 | 0 | 1 | 0 |
| Stress set: shared first word | 1 | 0 | 0 | 1 | 0 |
| Stress set: not in master records | 10 | 0 | 0 | 0 | 10 |
<!-- resolution:end -->

### Time and memory

<!-- timing:start -->
| Stage (test split) | Calls to the language model | Wall-clock time |
|---|---:|---:|
| Extraction of relations | 153 | 10.0 min |
| Vector search answers | 150 | 14.2 min |
| Keyword and vector search answers | 150 | 4.2 min |
| Router query plans | 150 | 3.2 min |
| Answers read from contract text after the graph step (questions of that type) | 25 | 0.4 min |

Peak memory of the language model: 6.89 GB.
<!-- timing:end -->

One run on 9 December 2026, on an Apple M3 Max laptop with 128 GB of memory that was running other jobs on its graphics processor at the same time, so the times are longer than on an idle machine.

## Run it yourself

You need macOS on Apple silicon (the language model runs with MLX), [uv](https://docs.astral.sh/uv/), and about 6 GB of free memory. The first run downloads the models, about 5 GB.

```
uv sync
uv run python scripts/make_data.py                              # invented documents and questions, seconds
uv run python scripts/extract.py --split dev --variant llm-only  # about 4 min
uv run python scripts/extract.py --split dev --variant gliner    # about 7 min
uv run python scripts/extract.py --split test --variant llm-only # about 10 min
uv run python scripts/resolution.py                             # seconds
uv run python scripts/run_qa.py --split dev --variant llm-only   # about 5 min
uv run python scripts/run_qa.py --split test --variant llm-only  # about 20 min
uv run python scripts/run_hybrid.py --split test                # about 5 min
uv run python scripts/make_tables.py                            # rewrites the tables above
uv run pytest
```

Decoding is greedy, so a rerun on the same library versions should give the same answers; times will differ. The per-question answers are in `results/answers-test.json`, and the extracted relations in `results/triples-test-llm-only.json`.

## How it works

The test documents are invented by a seeded program, because no public collection of company contracts comes with a complete list of the relations it states. The program writes 34 contracts between an invented buyer and 22 invented suppliers. Each contract becomes a header passage (the supplier and the plant), one or two annex passages (the parts, without repeating the supplier) and a commercial passage (payment terms and notice period). Thirty notes and emails name suppliers and parts without creating any contract, for example a quotation that was never ordered. Supplier names are written in varying forms: with or without the legal form, in capitals, or as the first word only. Because the generator knows every relation it wrote, extraction and answers can be checked exactly.

1. **Fixed schema.** Four entity types (contract, supplier, part, plant) and three relations (contract with supplier, contract covers part, contract delivers to plant), kept in `schema.py`. A small, agreed schema is what makes graph queries reliable; letting a model invent relation types gives near-duplicates that no query can use.
2. **Extraction.** The language model reads each passage and proposes relations in the schema as JSON. Code then checks every proposal: the relation must be in the schema, the contract number and the value must appear in the passage, and the value must match the master records for its type (a part number, a known plant, a known supplier). Anything that fails is rejected and logged, and every kept relation carries the id of the passage it came from.
3. **Name resolution.** Supplier names are matched to the master records by rules first (legal form and case removed, exact match, then a unique first word), then by fuzzy matching. A merge is made only when the best match is clearly ahead of the next; a name that fits several suppliers, or fits one only loosely, is not merged and is written to a review file for a person.
4. **Router.** The language model turns each question into a small query plan: graph, text, or graph then text, with the entity type asked for and the named entities it must be linked to. Code runs the plan on the graph. One query shape covers lookups, complete lists, counts and two-relation questions: find every entity of a type connected, through some contract, to every named entity.
5. **Graph then text.** For questions such as the payment terms of the contract under which a given supplier sends a given part to a given plant, the graph finds the contract, and vector search then looks only inside that contract's documents for the passage with the answer.
6. **Answers with their path.** A graph answer lists the relations it used, each with its source passage, so every step can be checked (`results/answers-test.json`, field `path`).

GLiNER was planned to mark entities before the language model reads a passage. On the dev split, limiting the model to GLiNER's entities made results worse: GLiNER marks the buyer as a company, and the model then recorded the buyer as the supplier of five contracts. The model alone made no errors on the dev split, so the test split uses the model alone; both dev runs are in `results/`.

The vector-only baseline uses the same model and the same answer prompt, with the 8 passages most similar to the question from BAAI/bge-small-en-v1.5. The first test run showed that vector search alone often misses passages that name an exact contract number, so a second baseline was added afterwards: keyword search (BM25, written in `retrieve.py`) and vector search fused by reciprocal rank, again 8 passages. It uses a standard equal-weight setting that was not tuned; a different weighting may find more single contracts, but it cannot make a list of passages into a complete list. Graph answers are written by code from the query result, so they cannot drop an item from a list; the model only writes the plan. All answers, from every system, are scored by the same grader, which maps supplier names back to the master records.

## What this does not show

- These are invented documents with a clean, regular structure. Real contracts are longer, scanned, inconsistent and full of exceptions, and extraction from them will make more mistakes than it did here. The result shows how the two approaches compare when extraction works, and the "perfect graph" column shows how little extraction cost on this text; it does not predict extraction quality on your documents.
- The questions were written by the same program as the documents, from templates. Real people ask in more varied ways, and some questions will fall between the routes.
- One model (Qwen3 8B, 4-bit), one embedding model, one seed, one run. Extraction missed one relation of 205 on the test split (the supplier of one contract), and that single miss cost 5 of the 150 answers, each of which needed that contract's supplier. A missed relation is silent, which is why a person should check a sample of extraction before trusting the graph. A larger model, a reranker or more passages might raise the text-only scores; this run did not measure that.
- Neo4j and Cypher from the original design were not used. The graph is small enough to hold in memory with NetworkX, and the router writes a fixed query shape rather than free Cypher. A real deployment of this size could do the same; a larger one would need a graph database.
- Matching against real master data, a review screen for uncertain merges, and the public multi-hop question sets named in the first design (MuSiQue, 2WikiMultihopQA) were not run. Those sets are built on Wikipedia, where a fixed business schema does not apply.

## Built on

| Name | Role | Licence |
|---|---|---|
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B), as [mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | Extracts relations, writes the query plans, writes the answers | Apache-2.0 |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Embedding model for vector search | MIT |
| [GLiNER](https://github.com/urchade/GLiNER) with [urchade/gliner_medium-v2.1](https://huggingface.co/urchade/gliner_medium-v2.1) | Marks entities in the dev-split comparison | Apache-2.0 (library and model) |
| [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) | Runs the language model on Apple silicon | MIT |
| [sentence-transformers](https://github.com/huggingface/sentence-transformers) | Runs the embedding model | Apache-2.0 |
| [NetworkX](https://github.com/networkx/networkx) | The graph and its queries | BSD-3-Clause |
| [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) | Fuzzy name matching | MIT |
| [PyTorch](https://github.com/pytorch/pytorch) | Runs GLiNER and the embedding model | BSD-3-Clause |

The documents and questions are generated by `src/knowledge_graph_rag/corpus.py` and `questions.py` and are part of this repository. Model licences were read on their model cards on 9 December 2026. See `NOTICE.md`.

## Licence

MIT, see `LICENSE`. The models and libraries keep their own licences, listed above.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
