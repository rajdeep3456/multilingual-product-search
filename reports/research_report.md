# Multilingual semantic product retrieval

## Abstract

We evaluate sparse, multilingual dense, and hybrid retrieval on a shared catalog of 292,451 ESCI products. Across 900 original queries, BM25 achieved 0.403 NDCG@10, zero-shot dense retrieval achieved 0.143, and hybrid retrieval with reranking achieved 0.490. Reranking improved the hybrid ranker by 0.085 NDCG@10 (paired 95% bootstrap CI [0.075, 0.096]). Random negatives outperformed mined hard negatives at the same 10,000-query budget. We report the 18 authored Hindi and Hinglish variants separately.

## Introduction

Product queries often omit attributes and mix descriptors across languages. Sparse retrieval can match identifiers and attributes precisely, while a multilingual encoder can link semantically related text with little token overlap. We ask which retrieval stages improve judged relevance and what latency they add.

## Related work

BM25 provides a probabilistic lexical baseline. Sentence-BERT makes independent query and document embeddings usable for similarity search, and multilingual distillation aligns embeddings using parallel text. RRF combines rankings directly. HNSW offers graph-based approximate search, and mMARCO offers a multilingual reranking model source. [BM25](https://doi.org/10.1561/1500000019) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [Multilingual distillation](https://arxiv.org/abs/2004.09813) · [RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [HNSW](https://arxiv.org/abs/1603.09320) · [mMARCO](https://arxiv.org/abs/2108.13897)

## Methodology and setup

Task 1 ESCI judgments are joined to product text using locale plus product ID. The split unit is the Unicode-normalized, case-folded source query. Derived Hindi and Hinglish queries inherit source judgments and share their source cluster in resampling. The grade vector is E/S/C/I = 3/2/1/0. Binary metrics use E/S. A randomly sampled and a retrieval-mined model share the encoder, temperature, optimizer, and batch formulation. Known E/S/C candidates are excluded as negatives, including within the batch. Exact and HNSW indexes use the same normalized embedding matrix. All methods retrieve against a shared catalog and generate up to 100 hits with warm-up excluded from latency. [ESCI](https://arxiv.org/abs/2206.06588) · [FAISS](https://arxiv.org/abs/2401.08281)

The earlier local preparation counted 48,300 original queries across English (29,842), Japanese (10,409), and Spanish (8,049), plus 18 authored Hindi and Hinglish variants. Each benchmark configuration selects a fixed catalog from the judged products of its sampled queries. The full Colab run used a Tesla T4 for model inference and training and CPU FAISS for vector search. All four training jobs ran for two epochs. Validation contained 300 original queries. Test contained 306 English, 297 Spanish, and 297 Japanese originals, plus nine Hindi and nine Hinglish variants from nine English sources. Absolute and paired 95% confidence intervals use 1,000 query-cluster bootstrap resamples. [Full run provenance](../results/esci_full/provenance.json) · [Local preparation statistics](../results/esci_pilot/dataset_statistics.json)

## Results

### Full ESCI run

The table reports NDCG@10 with 95% confidence intervals and warmed, single-query P95 retrieval latency. The full metrics include language and query slices, mean latency, MRR, precision, and recall. [Test metrics](../results/esci_full/test_summary.csv) · [Validation metrics](../results/esci_full/validation_summary.csv)

| Method | Original NDCG@10 [95% CI] | Derived NDCG@10 [95% CI] | Original P95 (ms) | Derived P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.403 [0.381, 0.423] | 0.041 [0.002, 0.101] | 584.24 | 39.71 |
| TF-IDF | 0.288 [0.267, 0.307] | 0.014 [0.003, 0.027] | 387.80 | 138.05 |
| Zero-shot dense, Flat | 0.143 [0.129, 0.157] | 0.035 [0.003, 0.075] | 136.72 | 147.42 |
| Zero-shot dense, HNSW | 0.141 [0.127, 0.156] | 0.035 [0.003, 0.075] | 16.75 | 11.28 |
| Tuned dense, random negatives (10,000) | 0.312 [0.293, 0.330] | 0.084 [0.015, 0.160] | 137.65 | 99.25 |
| Tuned dense, hard negatives (500) | 0.201 [0.185, 0.217] | 0.088 [0.015, 0.175] | 132.78 | 91.14 |
| Tuned dense, hard negatives (2,500) | 0.273 [0.254, 0.291] | 0.048 [0.012, 0.090] | 135.77 | 89.67 |
| Tuned dense, hard negatives (10,000) | 0.266 [0.247, 0.282] | 0.043 [0.007, 0.096] | 137.77 | 103.40 |
| Hybrid | 0.405 [0.384, 0.424] | 0.051 [0.005, 0.107] | 654.99 | 122.01 |
| Hybrid with reranking | **0.490 [0.468, 0.510]** | **0.102 [0.040, 0.168]** | 822.05 | 279.93 |

On original queries, zero-shot dense trailed BM25 by 0.260 NDCG@10 (paired 95% CI [−0.279, −0.239]). Their difference on the derived variants was −0.007 [−0.077, 0.040]. Fusion improved on its hard-negative dense component by +0.139 [0.126, 0.152] on original queries, bringing the hybrid score close to BM25. Reranking improved hybrid by +0.085 [0.075, 0.096] on original queries and +0.051 [0.021, 0.086] on derived queries. It achieved the highest observed NDCG@10 on both groups, with original-query P95 latency rising from 655 to 822 ms. [Paired bootstrap comparisons](../results/esci_full/test_contrasts.json)

![NDCG@10 with 95% confidence intervals and P95 latency for the 900 original queries](../results/esci_full/quality_latency_original.png)

![NDCG@10 with 95% confidence intervals and P95 latency for the 18 derived variants](../results/esci_full/quality_latency_derived.png)

[Original-query figure (PDF)](../results/esci_full/quality_latency_original.pdf) · [Derived-query figure (PDF)](../results/esci_full/quality_latency_derived.pdf)

### CPU pilot

The ESCI CPU pilot used 1,246 products and evaluated 24 original queries and 18 Hindi or Hinglish variants. The variants came from nine held-out English sources. Training used one epoch and up to 16 queries. The measured comparison covers all seven experiment questions using the small pilot configuration. [Test metrics by slice](../results/esci_pilot/test_summary.csv) · [Paired contrasts](../results/esci_pilot/test_contrasts.json) · [Run configuration and environment](../results/esci_pilot/provenance.json)

| Method | Original NDCG@10 | Derived NDCG@10 | Original P95 (ms) | Derived P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.714 | 0.360 | 2.80 | 0.86 |
| TF-IDF | 0.718 | 0.366 | 6.29 | 4.99 |
| Zero-shot dense | 0.539 | 0.475 | 94.64 | 76.36 |
| Tuned dense, random negatives | 0.543 | 0.465 | 109.60 | 114.17 |
| Tuned dense, hard negatives | 0.550 | 0.495 | 108.17 | 103.24 |
| Hybrid | 0.723 | 0.557 | 86.87 | 85.19 |
| Hybrid with reranking | 0.775 | 0.595 | 5,890.81 | 5,238.70 |

Zero-shot dense trailed BM25 on original queries by 0.175 NDCG@10. On derived queries it led BM25 by 0.115, with a paired 95% interval of [−0.052, 0.312]. Hybrid recovered much of the lexical strength on original queries and improved on tuned dense by 0.062 on derived queries. Reranking added 0.052 [0.033, 0.075] on original queries and 0.038 [0.012, 0.062] on derived queries relative to hybrid. On this CPU, the extra relevance cost several seconds at P95. The small sample limits the conclusions, especially for the nine derived source clusters. [Original quality and latency figure](../results/esci_pilot/quality_latency_original.pdf) · [Derived quality and latency figure](../results/esci_pilot/quality_latency_derived.pdf)

### Pretrained fixture

The pretrained CPU fixture run used 51 products, six authored source test queries, and seven Hindi or Hinglish rewrites of four source queries. NDCG@10 was higher for the zero-shot encoder than BM25 on the rewrites, and the cross-encoder had the highest NDCG@10 in both fixture groups. The cross-encoder also added latency. This fixture was designed to include lexical mismatches and is too small for a population claim. [Fixture metrics and slices](../results/pretrained_fixture/test_summary.csv) · [Paired contrasts](../results/pretrained_fixture/test_contrasts.json)

| Method | Source NDCG@10 | Derived NDCG@10 | Source P95 (ms) | Derived P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.919 | 0.390 | 0.17 | 0.16 |
| TF-IDF | 0.880 | 0.390 | 4.10 | 3.98 |
| Zero-shot dense | 0.916 | 0.795 | 80.71 | 110.88 |
| Tuned dense, random negatives | 0.918 | 0.795 | 198.45 | 138.74 |
| Tuned dense, hard negatives | 0.916 | 0.791 | 102.16 | 155.80 |
| Hybrid | 0.925 | 0.867 | 92.49 | 105.21 |
| Hybrid with reranking | 0.956 | 0.903 | 368.05 | 562.87 |

The source-query clustered 95% intervals for derived NDCG@10 were [0.102, 0.731] for BM25, [0.605, 0.908] for zero-shot dense, and [0.861, 0.942] for reranking. These intervals quantify variation among the authored source clusters in the fixture. Reported latency is a single local run and may reflect other activity on the machine. [Source quality and latency figure](../results/pretrained_fixture/quality_latency_original.pdf) · [Derived quality and latency figure](../results/pretrained_fixture/quality_latency_derived.pdf)

## Ablation studies

At the 10,000-query budget, hard negatives scored 0.0458 below random negatives on original queries (paired 95% CI [−0.0574, −0.0347]) and 0.0408 below on derived queries [−0.0918, −0.0002]. Hard-negative tuning improved on zero-shot dense by 0.1227 [0.1048, 0.1398] on original queries. The mined run selected 718 judged Irrelevant candidates and 9,282 unjudged candidates. Unjudged negatives may contain positives, which the run cannot quantify. [Full training history](../results/esci_full/training/hard_10000.json) · [Paired comparisons](../results/esci_full/test_contrasts.json)

At 500, 2,500, and 10,000 hard-negative training queries, original-query NDCG@10 was 0.201, 0.273, and 0.266. The 500-to-10,000 difference was +0.065 [0.049, 0.079]. Derived-query NDCG@10 was 0.088, 0.048, and 0.043, with a 500-to-10,000 difference of −0.045 [−0.091, −0.008]. The derived sample contains only nine source clusters. [Full metrics](../results/esci_full/test_summary.csv) · [Paired comparisons](../results/esci_full/test_contrasts.json)

On original queries, HNSW retained 98.8% of exact top-10 results on average. NDCG@10 fell by 0.0018 (paired 95% CI [−0.0035, −0.0005]) while P95 latency fell from 136.7 to 16.8 ms. The Flat and HNSW indexes occupied 449.2 MB and 528.8 MB, and their CPU build times were 1.07 and 126.54 seconds from the same embedding matrix. [Index benchmark](../results/esci_full/index_benchmark.json) · [Full metrics](../results/esci_full/test_summary.csv)

On the ESCI pilot, hard negatives improved derived NDCG@10 by 0.030 [0.006, 0.053] relative to random negatives at 16 training queries. The original-query difference was 0.007 [−0.004, 0.019]. The 16-query hard run retrieved mined negatives for 15 queries and used one random fallback. Across all 16 negatives, four were judged Irrelevant and 12 were unjudged. Derived NDCG@10 rose from 0.486 to 0.492 to 0.495 at 4, 8, and 16 queries. The first-to-last paired interval [−0.003, 0.021] includes zero. [Hard-negative history](../results/esci_pilot/training_hard_16.json) · [Paired contrasts](../results/esci_pilot/test_contrasts.json)

HNSW recovered the exact top 10 for every pilot test query with identical NDCG@10. The Flat index used 1.91 MB and took 1.4 ms to build from the shared embedding matrix. The HNSW index used 2.25 MB and took 30.9 ms to build. HNSW had no end-to-end P95 latency advantage at this catalog size. [Pilot index benchmark](../results/esci_pilot/index_benchmark.json)

The configured contrasts compare BM25 and TF-IDF against zero-shot dense, random against hard negatives at equal budgets, zero-shot against tuned dense, tuned dense against RRF, RRF against reranking, and multiple seeded prefixes of the hard-negative training set. On the pretrained fixture, the 2-, 4-, and 8-query hard-negative runs achieved derived NDCG@10 of 0.797, 0.795, and 0.791. The random- and hard-negative 8-query runs differed by about 0.004 in derived NDCG@10. Flat and HNSW had identical fixture NDCG@10. Their size and build measurements are recorded for comparison. [Fixture index benchmark](../results/pretrained_fixture/index_benchmark.json)

## Error analysis

In the full run, “bachchon ke liye rain booots” and “USB-C wali cabel” had zero NDCG@10 under BM25, zero-shot dense, hybrid, and reranking. On “bluetooth wale headfones,” those four methods scored 0.034, 0.344, 0.094, and 0.427. Across the nine Hindi variants, reranking reached 0.041 NDCG@10. Across the nine Hinglish variants, it reached 0.164. Each variant set is small and inherits source relevance judgments. [Test metrics by language](../results/esci_full/test_summary.csv)

On the ESCI variant “bachchon ke liye rain booots,” zero-shot retrieved no judged gain in the first ten ranks, while BM25 reached NDCG@10 of 0.238 and reranking reached 0.339. The exact token “rain” remained available to BM25 despite the misspelled product noun. For “USB-C wali cabel,” BM25 scored 0.609, zero-shot scored 0.544, and reranking scored 0.767. On “bluetooth wale headfones,” zero-shot scored 1.000, compared with 0.874 for BM25 and 0.962 for reranking. These examples show how lexical attributes and multilingual similarity contributed differently across queries. Per-query rankings are in the local pilot output.

The fixture contains a transliterated query with misspellings, “bina taar ka wireles keybord.” Its terms have zero overlap with “Compact wireless keyboard,” so BM25 cannot retrieve the exact match. By comparison, “hiking ke liye laal backpack” retains two English terms from “Red hiking backpack with rain cover.” Inspect per-query rankings alongside the source query and qrels to distinguish token mismatch, category ambiguity, alternative products, and changes introduced by reranking.

## Limitations

Sparse judgments introduce unjudged relevant items and optimistic assumptions about inherited labels. The provided translations are author-checked and are synthetic user inputs. A bilingual second review and new product judgments would help measure transfer to genuine Hindi and Hinglish search. Approximate index behavior depends on corpus size and graph parameters. Single-request latency does not measure serving throughput.

## Conclusion

The full ESCI run found that cross-encoder reranking yielded the highest NDCG@10, with an increase in P95 latency. BM25 remained a strong baseline on original queries, and HNSW traded a small loss in judged relevance for lower zero-shot retrieval latency. Random negatives led the matched-budget dense comparison, reversing the derived-query ordering seen in the CPU pilot. The nine source clusters limit conclusions about Hindi and Hinglish generalization.

## References

1. Reddy et al. (2022). [Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search](https://arxiv.org/abs/2206.06588).
2. Robertson and Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019).
3. Reimers and Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084).
4. Reimers and Gurevych (2020). [Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation](https://arxiv.org/abs/2004.09813).
5. Cormack, Clarke, and Büttcher (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).
6. Malkov and Yashunin (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320).
7. Bonifacio et al. (2022). [mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset](https://arxiv.org/abs/2108.13897).
8. Douze et al. (2024). [The Faiss Library](https://arxiv.org/abs/2401.08281).
