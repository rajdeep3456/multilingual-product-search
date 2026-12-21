# Data inputs

Run `python -m scripts.project prepare` for the official ESCI release. The downloader uses the Git LFS media endpoint and stores source files under `data/raw`. Keep separate raw directories when comparing source revisions.

Amazon publishes ESCI under Apache 2.0. See the upstream dataset repository for its terms and attribution. [ESCI repository](https://github.com/amazon-science/esci-data#license)

The small translation manifest contains authored variants of nine US Task 1 queries, each verified against the official examples Parquet with at least one Exact judgment. The author checked the translations for product intent and preservation of stated attributes. Three Hinglish rows contain deliberate misspellings. Every variant inherits judgments from its matching English source. The review status records author checks and can also represent a future independent bilingual review with `human_approved`. Unreviewed variants are excluded by the pipeline.
