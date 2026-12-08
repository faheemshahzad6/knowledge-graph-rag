Status: placeholder. Nothing here has been run yet.

# Knowledge graph beside vector search

Entities and relations extracted from documents into a graph with a fixed schema, used as a deterministic layer beside vector search for questions about relations, lists and counts.

The public description of this build is at https://www.coreferent.com/work/knowledge-graph-rag. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Schema fixed in advance (entity types, relation types) and stored as code; extraction may only emit those types.
- Entity spans: GLiNER with the schema labels. Relations: an open language model proposes triples within the schema; every triple keeps the passage id it came from.
- Entity resolution: normalised names, rules and master-record matching; uncertain merges written to a review file.
- Router: a classifier or rules decide graph query, vector search, or both (graph narrows the set, vector search finds passages).
- Answers list the graph path and link each edge to its source passage.

## Planned stages

- [ ] Schema definition for the test domain
- [ ] GLiNER entity extraction
- [ ] Relation extraction to schema-limited triples
- [ ] Entity resolution with review file
- [ ] Loading into Neo4j and Cypher templates
- [ ] Question router
- [ ] Evaluation against vector-only answers

## Datasets

| Name | Licence | Link |
|---|---|---|
| MuSiQue (multi-hop questions) | CC BY 4.0 | https://github.com/StonyBrookNLP/musique |
| 2WikiMultihopQA | Apache-2.0 | https://github.com/Alab-NII/2wikimultihop |

## Models

| Name | Licence | Link |
|---|---|---|
| urchade/gliner_multi_pii-v1 or another GLiNER checkpoint (licence checked per checkpoint) | Apache-2.0 | https://github.com/urchade/GLiNER |
| BAAI/bge-m3 | MIT | https://huggingface.co/BAAI/bge-m3 |
| Qwen/Qwen3-8B (relation extraction) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-8B |

## Libraries

| Name | Licence | Link |
|---|---|---|
| Neo4j Community Edition | GPL-3.0 | https://github.com/neo4j/neo4j |
| GLiNER | Apache-2.0 | https://github.com/urchade/GLiNER |
| sentence-transformers | Apache-2.0 | https://github.com/huggingface/sentence-transformers |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: answer exact match and F1 on the answerable MuSiQue dev questions, split by number of hops.
- Metric 2: supporting-paragraph recall, the share of gold supporting paragraphs cited.
- Baseline: vector-only retrieval-augmented answering with the same answer model and the same number of passages.
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/knowledge_graph_rag/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
