# Implementation plan

1. Acquire ESCI, validate joins and labels, group splits by normalized query, and audit Hindi and Hinglish derivatives.
2. Implement BM25, TF-IDF and pretrained dense retrieval behind one interface.
3. Train a shared-weight bi-encoder with explicit random or mined negatives and contrastive loss.
4. Persist and compare flat and HNSW FAISS indexes.
5. Add reciprocal rank fusion and cross-encoder reranking.
6. Run a shared-corpus evaluation with bootstrap intervals, slices, MLflow and publication figures.
7. Serve the rankers through FastAPI and build a Streamlit comparison interface.
8. Verify with synthetic fixtures and document CPU and Colab workflows.

Data flows from `src/data` through `src/training` and `src/retrieval` into `src/evaluation` and `src/api`. Configurations define experiments. Raw and generated artifacts live outside tracked source.

Acceptance requires query-disjoint splits, unchanged raw data, independent baselines, both training strategies, reloadable indexes, all requested metrics and comparisons, API and CI coverage, and a reproducible measured smoke run. Full-scale outcomes are reported only if measured.
