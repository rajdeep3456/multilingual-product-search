# Implementation and verification

| Phase | Implementation | Verification |
| --- | --- | --- |
| 1. Data pipeline | Official ESCI acquisition, schema checks, query grouping, conflict quarantine, and derivative provenance | Core cleaning, split, normalization, and protocol checks passed on the authored fixture. The official examples Parquet was opened and queried. |
| 2. Baselines | BM25, sparse TF-IDF, and multilingual sentence-transformer retrieval | BM25 fixture ranking and measured BM25 evaluation passed. |
| 3. Contrastive training | Random and dual-miner hard negatives, masked in-batch loss, checkpoints and histories | Tests verified known E/S/C exclusions and an exhausted negative pool. |
| 4. Vector indexing | Flat and HNSW indexes, reload, rebuild, and benchmark output | Integration test covers both indexes and dimension validation. |
| 5. Fusion and reranking | RRF and multilingual cross-encoder reranking | Core fusion checks passed. Integration test exercises reranking and candidate depth. |
| 6. Evaluation | Ranking metrics, latency, slices, clustered bootstrap, paired contrasts, figures and MLflow | Hand-checked metric tests passed. The dependency-free BM25 run measured original fixture and derived queries separately. |
| 7. Application | FastAPI service, ranker comparison, Streamlit results browser, Docker | API tests exercise health, search, comparison, and request validation. |
| 8. Reproduction | README, report, Colab/Kaggle workflow and GitHub Actions | Source compilation and all seven dependency-free core checks passed. |

## Local verification

- Python 3.11 pytest passed all 12 tests, including parity between streamed and in-memory protocol selection. The Windows environment uses FAISS 1.12.0 after a newer wheel encountered a DLL initialization error.
- Offline and pretrained fixture runs completed with 10 rankers, Flat and HNSW benchmarks, query-level results, CSV tables, PNG and PDF figures, and MLflow tracking. Checkpoint token IDs and attention masks matched the base encoder across English, Spanish, Japanese, Hindi and Hinglish inputs.
- A loaded eight-method FastAPI instance served a Hindi comparison request. Streamlit rendered both results with the relevance scores and retrieval timing.
- The notebook code cells and Python modules compile. The hosted notebook and Docker build have not been executed in this workspace.
- The official ESCI product file matched its published SHA-256. Preparation produced 48,300 original Task 1 queries and attached all 18 authored variants to held-out sources. The complete CPU pilot ran ten rankers and recorded tables, confidence intervals, indexes, training histories, and charts.
- The full preset completed on a Colab Tesla T4. Its archive and configuration were validated, and aggregate NDCG@10 was cross-checked against the exported query-level results. Published metrics, confidence intervals, training histories, charts, and provenance are in [results/esci_full](results/esci_full/test_summary.csv).
