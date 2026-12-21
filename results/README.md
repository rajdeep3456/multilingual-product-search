# Results

Run configurations write reports to `results/local/`. Each experiment saves the resolved configuration, dataset SHA-256, CPU or GPU environment, validation and test summaries, per-query rankings, paired bootstrap contrasts, index build measurements, chart files, model checkpoints, and contrastive histories. Generated models, indexes, and ESCI data are excluded from version control.

- [Full ESCI Colab run](esci_full/test_summary.csv) reports ten rankers on 900 original and 18 derived test queries against 292,451 products. The export includes [paired confidence intervals](esci_full/test_contrasts.json), [run provenance](esci_full/provenance.json), and charts for [original](esci_full/quality_latency_original.pdf) and [derived](esci_full/quality_latency_derived.pdf) queries.
- [ESCI CPU pilot](esci_pilot/test_summary.csv) reports all ten rankers on 24 original and 18 derived test queries against 1,246 products.
- [Pretrained fixture results](pretrained_fixture/test_summary.csv) use the two pretrained multilingual models with the small, authored fixture.
- [BM25 fixture check](fixture_bm25.json) runs independently of external packages.
