"""Measure a dependency-free BM25 pass over the synthetic fixture."""
from pathlib import Path

from src.data.pipeline import read_json, write_json
from src.evaluation.protocol import configuration, sample_protocol
from src.evaluation.runner import evaluate, provenance
from src.retrieval.rankers import BM25


def main() -> None:
    config = configuration(Path("configs/smoke.json"))
    rows, products = sample_protocol(read_json(Path(config["data"])), config)
    details, summary, contrasts = evaluate({"bm25": BM25(products)}, rows, config, "test")
    output = Path("results/fixture_bm25.json")
    write_json(output, {**provenance(config), "scope": "synthetic fixture, BM25 only", "products": len(products),
                        "summary": summary, "queries": details, "contrasts": contrasts})
    for row in summary:
        if row["slice"] == "all":
            print(row)


if __name__ == "__main__":
    main()
