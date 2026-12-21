# Multilingual Semantic Product Search with Contrastive Learning and Hybrid Ranking

This project investigates whether multilingual sentence embeddings, retrieval-mined hard negatives, rank fusion, and cross-encoder reranking improve ESCI product search. Evaluation uses a shared catalog and query set across methods and reports both ranking quality and CPU/GPU retrieval time.

## Setup

Run commands from the project root with Python 3.11. For a CPU environment, install PyTorch from its CPU wheel index before the remaining dependencies.

```sh
python -m venv .venv
# POSIX: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest
```

## Reproduce

```sh
# Fully local end-to-end smoke with randomly initialized tiny transformer weights.
python -m scripts.bootstrap_fixture
python -m scripts.project run --config configs/offline.json

# Pretrained CPU smoke on the same authored QA fixture, with Hugging Face downloads.
python -m scripts.project run --config configs/smoke.json

# ESCI preparation and a small pretrained CPU pilot.
python -m scripts.project prepare
python -m scripts.project run --config configs/esci_pilot.json

# Main ESCI experiment, with optional --device cuda for training and inference.
python -m scripts.project run --config configs/full.json

# Rebuild vector indexes from saved checkpoints and regenerate figures from metrics.
python -m scripts.project rebuild --config configs/full.json
python -m scripts.project figures results/local/full
```

The [Colab/Kaggle notebook](notebooks/colab_training.ipynb) includes installation, tests, training, evaluation, and metrics export. ESCI acquisition needs network access, approximately 1.2 GB of raw storage, and RAM for preprocessing. Model downloads and experiment artifacts require additional disk space. Configure dataset size, sequence length, batch size, and device in `configs/`. Archive package versions and the ESCI revision for exact reproduction. The runner records package versions and input hashes. Model revisions are pinned, and the acquisition command accepts `--revision`.

## Data and judgments

Amazon ESCI contains English, Spanish and Japanese shopping queries. The pipeline downloads the official examples and product files, validates Parquet schemas, records SHA-256 hashes, and selects Task 1 judgments. Products are identified by locale and product ID. Unicode is normalized with NFC, whitespace is collapsed, and the lexical tokenizers retain accents and combining marks. Japanese lexical retrieval uses character tokens. Language identification combines locale metadata, script detection, and explicit variant annotations. Missing title values fall back to description, and records with neither field are excluded. Repeated judgments are deduplicated and conflicting labels are quarantined in the processed artifact. The raw files and official split are preserved in the downloaded release. The processed split uses seeded assignment of normalized query groups across locales, with reviewed translation sources reserved for test. [Amazon ESCI repository](https://github.com/amazon-science/esci-data) · [ESCI benchmark paper](https://arxiv.org/abs/2206.06588)

| Label | Meaning | Grade | Binary relevant |
| --- | --- | ---: | --- |
| E | Exact | 3 | Yes |
| S | Substitute | 2 | Yes |
| C | Complement | 1 | No |
| I | Irrelevant | 0 | No |

The grading policy is a project choice. NDCG uses exponential gain and binary metrics use E/S. Dataset-level Recall uses the known positives among the available judgments. Unjudged items contribute zero gain, and fixed-denominator Precision@10 counts missing ranks as zero. Queries with no positive judgment receive zero for the corresponding metric.

Hindi and Hinglish variants retain their English source, transformation method, review status, and spelling flag. The included variants are author-checked for intent and naturalness. Independent bilingual validation remains pending. Only variants with matched held-out English sources enter the ESCI evaluation, and derived results are reported separately. Inherited judgments assume equivalent intent, which is increasingly uncertain for spelling variants or ambiguous terms. The experiment runner streams the prepared dataset and keeps the selected product catalog in memory.

## Retrieval and experiment design

BM25 uses an inverted index and positive Robertson IDF. TF-IDF uses scikit-learn sparse cosine similarity. The zero-shot dense baseline embeds queries and products separately with a shared multilingual MiniLM encoder. FAISS uses cosine similarity through normalized inner products. Contrastive fine-tuning uses a temperature-scaled softmax over one E/S target, one explicit negative, and the rest of the batch. E/S/C judgments for the same normalized query are masked from the negative logits. Random and hard runs use the same seed and training size. The hard strategy prioritizes zero-shot dense and BM25 results merged by RRF. Unjudged negatives may include relevant products, so the runner records their frequency. [Multilingual embedding model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

RRF merges the BM25 and tuned dense lists by ranks. The mMARCO cross-encoder scores the first configured fused candidates as query–product pairs and preserves the fused remainder. Scores in the API are method-specific ranking signals. [RRF paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [Cross-encoder model](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)

The experiment contrasts cover lexical versus zero-shot dense, random versus hard negatives, zero-shot versus fine-tuned dense, dense versus hybrid, hybrid versus reranked, training size, and flat versus HNSW plus quality versus latency. Original queries are sampled by language, with source-linked derived queries carried over from test. The catalog is the union of judged products across the sampled splits. Training negatives use the training-side catalog. Validation and test reports contain NDCG@5/10, MRR@10, Recall@10/100, Precision@10, mean and P95 warmed single-query latency, 95% source-cluster bootstrap intervals, and paired deltas. Reports include language, length, training-term frequency, code mixing, and annotated spelling slices. ANN overlap at 10 uses the exact index as the reference.

## Results

The full ESCI preset ran on a Colab Tesla T4 with 292,451 products, 900 original test queries, and 18 authored Hindi and Hinglish variants from nine English sources. Brackets show 95% bootstrap confidence intervals for NDCG@10.

| Method | Original NDCG@10 [95% CI] | Derived NDCG@10 [95% CI] | Original P95 (ms) |
| --- | ---: | ---: | ---: |
| BM25 | 0.403 [0.381, 0.423] | 0.041 [0.002, 0.101] | 584 |
| Zero-shot dense | 0.143 [0.129, 0.157] | 0.035 [0.003, 0.075] | 137 |
| Tuned dense, random negatives | 0.312 [0.293, 0.330] | 0.084 [0.015, 0.160] | 138 |
| Tuned dense, hard negatives | 0.266 [0.247, 0.282] | 0.043 [0.007, 0.096] | 138 |
| Hybrid | 0.405 [0.384, 0.424] | 0.051 [0.005, 0.107] | 655 |
| Hybrid with reranking | **0.490 [0.468, 0.510]** | **0.102 [0.040, 0.168]** | 822 |

Reranking improved hybrid retrieval by 0.085 NDCG@10 on original queries (paired 95% CI [0.075, 0.096]) and by 0.051 on the derived variants (paired 95% CI [0.021, 0.086]). At 10,000 training queries, random negatives outperformed mined hard negatives on both test groups. The derived estimates reflect nine authored source clusters. [Research report](reports/research_report.md) · [Full metrics](results/esci_full/test_summary.csv) · [Paired comparisons](results/esci_full/test_contrasts.json)

![Full ESCI original-query NDCG@10 with 95% confidence intervals and P95 latency](results/esci_full/quality_latency_original.png)

[Derived-query chart](results/esci_full/quality_latency_derived.png) · [Earlier CPU pilot](results/esci_pilot/test_summary.csv)

```sh
mlflow ui --backend-store-uri sqlite:///mlruns/tracking.db
```

## Demo

Use the same Hugging Face cache for running experiments and starting the API. In this workspace the downloaded models are in `artifacts/huggingface`. PowerShell users can set `$env:HF_HOME = "$PWD/artifacts/huggingface"` before starting the API to reuse them.

Set `SEARCH_RESULTS=results/esci_full` to browse the published Colab tables and figures directly in Streamlit.

```sh
python -m uvicorn src.api.main:app
python -m streamlit run app/streamlit_app.py
```

`GET /health` lists the catalog size and available rankers. Send `{"query":"वायरलेस कीबोर्ड","method":"zero_shot","k":5}` to `POST /search`, or `{"query":"bina taar ka keyboard","left":"bm25","right":"zero_shot","k":5}` to `POST /compare`. The default service uses the smoke configuration. With trained artifacts it serves the full set of rankers, and before training it exposes BM25 and TF-IDF. Set `SEARCH_CONFIG` to select a different experiment. Streamlit reads `SEARCH_API` and `SEARCH_RESULTS` from its environment. For a GPU run, set the selected config's `device` to match the saved run before serving.

```sh
docker build -t multilingual-search .
docker run --rm -p 8000:8000 multilingual-search
docker run --rm -p 8501:8501 -e SEARCH_API=http://host.docker.internal:8000 multilingual-search \
  python -m streamlit run app/streamlit_app.py --server.address=0.0.0.0
```

## Limitations and next experiments

ESCI judgments are incomplete for corpus-wide retrieval. Catalog size and method latency depend on the configured sample and hardware. Locale and script cues miss some language switches, and phonetic spelling variation is annotated only where authored. Follow-up work could add independent bilingual judgments, query-family splits beyond normalized duplicates, robust Japanese segmentation, and larger ANN sweeps with batched and concurrent load.
