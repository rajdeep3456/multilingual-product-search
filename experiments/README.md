# Experiment matrix

| Question | Comparison | Primary evidence |
| --- | --- | --- |
| Do multilingual embeddings help? | BM25 and TF-IDF vs zero-shot dense | Paired NDCG@10 differences by query origin |
| Does retrieval mining improve supervision? | Random vs hard negatives at the same maximum sample size | Paired NDCG@10 and negative provenance counts |
| Does contrastive tuning improve retrieval? | Zero-shot vs tuned hard-negative encoder | Paired NDCG@10 and MRR@10 |
| Does rank fusion help? | Tuned dense vs BM25–dense RRF | Paired NDCG@10 and Recall@100 |
| Does the cross-encoder improve the head of the list? | RRF vs cross-encoder over the configured head | NDCG@5, NDCG@10 and P95 latency |
| How does training volume affect relevance? | Nested hard-negative training subsets | NDCG@10 across sample sizes and recorded training counts |
| How do relevance and latency trade off? | All retrieval methods plus exact FAISS vs HNSW | NDCG@10, mean/P95 latency, top-10 exact overlap and index footprint |

Use validation for design changes and test once a configuration is selected. The repository reports the fixed presets as written. Sample caps and training sizes are configured under [configs](../configs/). Generalization claims require additional query samples or independent judgments.
