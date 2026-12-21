"""Shared deterministic query sample and catalog for training, evaluation and serving."""
import random
from pathlib import Path

from src.data.pipeline import read_json


def configuration(path: Path) -> dict:
    cfg = read_json(path)
    parent = cfg.pop("extends", None)
    if parent:
        base = configuration(Path(parent))
        cfg["training"] = {**base["training"], **cfg.get("training", {})}
        cfg = {**base, **cfg}
    return cfg


def sample_protocol(data: dict, cfg: dict) -> tuple[list[dict], list[dict]]:
    selected = sample_queries(data["queries"], cfg)
    ids = {pid for row in selected for pid in row["qrels"]}
    return selected, [product for product in data["products"] if product["id"] in ids]


def load_protocol(path: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    """Stream the prepared catalog and retain only products in the sampled protocol."""
    import ijson

    with path.open("rb") as handle:
        selected = sample_queries(list(ijson.items(handle, "queries.item")), cfg)
    ids = {pid for row in selected for pid in row["qrels"]}
    with path.open("rb") as handle:
        products = [product for product in ijson.items(handle, "products.item") if product["id"] in ids]
    return selected, products


def sample_queries(rows: list[dict], cfg: dict) -> list[dict]:
    selected = []
    required_test = {row["source_id"] for row in rows if row["origin"] == "derived"}
    for split in ("train", "validation", "test"):
        by_language = {}
        for row in sorted(rows, key=lambda q: q["id"]):
            if row["origin"] == "original" and row["split"] == split:
                by_language.setdefault(row["language"], []).append(row)
        rng = random.Random(cfg["seed"])
        for bucket in by_language.values():
            rng.shuffle(bucket)
        required = [row for bucket in by_language.values() for row in bucket if row["id"] in required_test]
        buckets = [[row for row in bucket if row["id"] not in required_test] for bucket in by_language.values()]
        ordered = [bucket[i] for i in range(max(map(len, buckets), default=0)) for bucket in buckets
                   if i < len(bucket)]
        cap = cfg[f"{split}_query_cap"]
        selected.extend(required + (ordered[:max(0, cap - len(required))] if cap else ordered))
    ids = {row["id"] for row in selected}
    selected.extend(row for row in rows if row["origin"] == "derived" and row["source_id"] in ids)
    return selected
