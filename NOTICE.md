# Third-party notices

This repository's own code is under the MIT licence (see `LICENSE`). It uses the following models and libraries, each under its own licence. None of their files are copied into this repository; they are downloaded when the scripts run.

## Models

- Qwen3 8B, https://huggingface.co/Qwen/Qwen3-8B, Apache License 2.0. Used in the 4-bit MLX conversion mlx-community/Qwen3-8B-4bit, https://huggingface.co/mlx-community/Qwen3-8B-4bit, Apache License 2.0 (revision 545dc4251c05440727734bcd94334791f6ab0192).
- BAAI/bge-small-en-v1.5, https://huggingface.co/BAAI/bge-small-en-v1.5, MIT License (revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
- urchade/gliner_medium-v2.1, https://huggingface.co/urchade/gliner_medium-v2.1, Apache License 2.0 (revision 40ec419335d09393f298636f471328b722c6da9e). Its encoder is based on microsoft/deberta-v3-base, MIT License.

## Libraries

- GLiNER, https://github.com/urchade/GLiNER, Apache License 2.0
- MLX and mlx-lm, https://github.com/ml-explore/mlx and https://github.com/ml-explore/mlx-lm, MIT License
- sentence-transformers, https://github.com/huggingface/sentence-transformers, Apache License 2.0
- Transformers, https://github.com/huggingface/transformers, Apache License 2.0
- PyTorch, https://github.com/pytorch/pytorch, BSD-3-Clause License
- NetworkX, https://github.com/networkx/networkx, BSD-3-Clause License
- RapidFuzz, https://github.com/rapidfuzz/RapidFuzz, MIT License
- NumPy, https://github.com/numpy/numpy, BSD-3-Clause License

## Data

The documents, master records and questions are invented by a seeded program in this repository (`src/knowledge_graph_rag/corpus.py`, `src/knowledge_graph_rag/questions.py`). No public or private dataset is used. Any resemblance of an invented company name to a real company is unintended.

Licences were read on the model cards and repositories on 9 December 2026. Check them again before any release, because they can change.
