"""Train, index, benchmark and record the configured retrieval experiments."""
import csv
import hashlib
import platform
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.data.pipeline import read_json, write_json
from src.evaluation.metrics import aggregate, scores, slices, term_frequency
from src.evaluation.protocol import load_protocol
from src.models.encoder import BiEncoder
from src.retrieval.rankers import BM25, Hybrid, Reranker, Tfidf
from src.retrieval.vector import Dense, VectorIndex
from src.training.contrastive import train


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def provenance(cfg: dict) -> dict:
    return {"configuration": cfg, "data_sha256": file_sha256(Path(cfg["data"]))}


def build_indexes(encoder, products: list[dict], output: Path, cfg: dict, approximate: bool) -> dict:
    import faiss

    start = perf_counter()
    vectors = encoder.encode_products([p["text"] for p in products], cfg["embedding_batch"])
    embedding_seconds = perf_counter() - start
    sizes = {}
    ids = [p["id"] for p in products]
    faiss.omp_set_num_threads(cfg["threads"])
    for kind in (("flat", "hnsw") if approximate else ("flat",)):
        start = perf_counter()
        index = VectorIndex.build(vectors, ids, kind, cfg["hnsw_neighbors"], ef_search=cfg["hnsw_ef_search"])
        seconds = perf_counter() - start
        path = output / f"{kind}.faiss"
        index.save(path)
        sizes[kind] = {"embedding_seconds": embedding_seconds, "index_seconds": seconds,
                       "index_bytes": path.stat().st_size, "dimension": index.index.d}
    return sizes


def first_encoder(cfg: dict) -> BiEncoder:
    return BiEncoder(cfg["encoder"], cfg["device"], cfg["max_length"], cfg.get("encoder_revision"))


def all_rankers(cfg: dict, products: list[dict], output: Path) -> dict:
    import faiss
    import torch

    torch.set_num_threads(cfg["threads"])
    faiss.omp_set_num_threads(cfg["threads"])
    bm25 = BM25(products)

    def load(name, kind="flat", encoder=None):
        if encoder is None:
            encoder = BiEncoder(str(output / name / "model"), cfg["device"], cfg["max_length"])
        index = VectorIndex.load(output / name / f"{kind}.faiss")
        if index.ids != [p["id"] for p in products]:
            raise ValueError(f"Index {name}/{kind} was built for a different catalog")
        return Dense(encoder, index)

    zero_flat = load("zero", encoder=first_encoder(cfg))
    zero_hnsw = load("zero", "hnsw", zero_flat.encoder)
    random_dense = load("random")
    hard_dense = load(f"hard_{max(cfg['training_sizes'])}")
    hybrid = Hybrid(bm25, hard_dense, cfg["fusion_depth"], cfg["fusion_constant"])
    return {"bm25": bm25, "tfidf": Tfidf(products), "zero_shot": zero_flat,
            "zero_hnsw": zero_hnsw, "dense_random": random_dense, "dense_hard": hard_dense,
            "hybrid": hybrid, "rerank": Reranker(hybrid, products, cfg["reranker"], cfg["rerank_depth"],
                                                cfg["device"], cfg.get("reranker_revision"))}


def evaluate(rankers: dict, rows: list[dict], cfg: dict, split: str) -> tuple[list, list, list]:
    frequencies = term_frequency(rows)
    queries = [row for row in rows if row["split"] == split]
    if not queries:
        raise ValueError(f"No queries for {split}")
    details, summaries = [], []
    exact = {}
    for method, ranker in rankers.items():
        ranker.search(queries[0]["query"], 100)  # Warm-up excluded from the latency sample.
        groups = defaultdict(list)
        for row in queries:
            start = perf_counter()
            hits = ranker.search(row["query"], 100)
            duration = (perf_counter() - start) * 1000
            ids = [hit.product_id for hit in hits]
            if method == "zero_shot":
                exact[row["id"]] = set(ids[:10])
            result = {"method": method, "id": row["id"], "source_id": row.get("source_id", row["id"]),
                      "origin": row["origin"], "language": row["language"], "split": split,
                      "query": row["query"], "latency_ms": duration, "retrieved": ids,
                      "metrics": scores(ids, row["qrels"])}
            if method == "zero_hnsw":
                target = exact[row["id"]]
                result["metrics"]["ann_overlap@10"] = len(target.intersection(ids[:10])) / len(target)
            details.append(result)
            for bucket in ["all", *slices(row, frequencies, cfg["rare_max"])]:
                groups[(row["origin"], bucket)].append(result)
        for (origin, bucket), subset in sorted(groups.items()):
            summaries.append({"method": method, "origin": origin, "slice": bucket, "split": split,
                              **aggregate(subset, cfg["bootstrap"], cfg["seed"])})
    contrasts = []
    pairs = [("bm25", "zero_shot"), ("tfidf", "zero_shot"), ("dense_random", "dense_hard"),
             ("zero_shot", "dense_hard"), ("dense_hard", "hybrid"), ("hybrid", "rerank"),
             ("zero_shot", "zero_hnsw")]
    if len(cfg["training_sizes"]) > 1:
        pairs.append((f"dense_hard_{min(cfg['training_sizes'])}", "dense_hard"))
    keyed = {(r["method"], r["id"]): r for r in details}
    for before, after in pairs:
        for origin in ("original", "derived"):
            differences = []
            for result in details:
                prior = keyed.get((before, result["id"]))
                if result["method"] == after and result["origin"] == origin and prior:
                    delta = {key: result["metrics"][key] - value for key, value in prior["metrics"].items()}
                    differences.append({**result, "metrics": delta,
                                        "latency_ms": result["latency_ms"] - prior["latency_ms"]})
            if differences:
                contrasts.append({"before": before, "after": after, "origin": origin, "split": split,
                                  **aggregate(differences, cfg["bootstrap"], cfg["seed"])})
    return details, summaries, contrasts


def run(cfg: dict, index_only: bool = False) -> None:
    import faiss
    import torch

    torch.set_num_threads(cfg["threads"])
    faiss.omp_set_num_threads(cfg["threads"])
    output = Path(cfg["output"])
    rows, products = load_protocol(Path(cfg["data"]), cfg)
    if not products:
        raise ValueError("Protocol selected an empty catalog")
    matching = provenance(cfg)
    if index_only:
        previous = read_json(output / "provenance.json")
        if matching != {key: previous[key] for key in matching}:
            raise ValueError("Rebuild requires the original configuration and dataset")
    else:
        (output / "provenance.json").unlink(missing_ok=True)
    sizes = sorted(set(cfg["training_sizes"]))
    if not sizes or sizes[0] <= 0:
        raise ValueError("Training sizes must be positive")

    zero = first_encoder(cfg)
    print(f"Indexing {len(products):,} products with the base encoder", flush=True)
    indexes = {"zero": build_indexes(zero, products, output / "zero", cfg, approximate=True)}
    training_rows = [q for q in rows if q["split"] == "train"]
    training_ids = {pid for row in training_rows for pid in row["qrels"]}
    training_products = [p for p in products if p["id"] in training_ids]
    miners = ()
    if not index_only:
        vectors = zero.encode_products([p["text"] for p in training_products], cfg["embedding_batch"])
        miners = (BM25(training_products), Dense(zero, VectorIndex.build(vectors, [p["id"] for p in training_products])))
    jobs = [("random", "random", max(sizes))] + [(f"hard_{size}", "hard", size) for size in sizes]
    histories = {}
    for name, strategy, limit in jobs:
        path = output / name
        settings = {**cfg["training"], "seed": cfg["seed"], "strategy": strategy, "limit": limit}
        if not index_only:
            print(f"Training {name} with up to {limit:,} queries", flush=True)
            model = first_encoder(cfg)
            histories[name] = train(model, training_rows, training_products, settings, path, miners)
        else:
            model = BiEncoder(str(path / "model"), cfg["device"], cfg["max_length"])
        indexes[name] = build_indexes(model, products, path, cfg, approximate=False)
    write_json(output / "index_benchmark.json", indexes)
    if index_only:
        return
    del model, zero, miners
    rankers = all_rankers(cfg, products, output)
    for size in sizes[:-1]:
        path = output / f"hard_{size}"
        encoder = BiEncoder(str(path / "model"), cfg["device"], cfg["max_length"])
        rankers[f"dense_hard_{size}"] = Dense(encoder, VectorIndex.load(path / "flat.faiss"))
    report = {}
    for split in ("validation", "test"):
        print(f"Evaluating {len(rankers)} rankers on {split}", flush=True)
        details, summary, contrasts = evaluate(rankers, rows, cfg, split)
        write_json(output / f"{split}_queries.json", details)
        write_json(output / f"{split}_summary.json", summary)
        write_json(output / f"{split}_contrasts.json", contrasts)
        fields = sorted(set().union(*[dict(row).keys() for row in summary]))
        with (output / f"{split}_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
        report[split] = summary
    metadata = {**matching, "catalog_size": len(products), "python": sys.version,
                "platform": platform.platform(), "processor": platform.processor(),
                "packages": {name: version(name) for name in ("torch", "transformers", "sentence-transformers",
                                                              "faiss-cpu", "scikit-learn", "numpy", "ijson",
                                                              "pyarrow", "matplotlib", "mlflow")}}
    write_json(output / "provenance.json", metadata)
    from src.evaluation.figures import figures

    figures(output)
    if cfg["mlflow"]:
        track(output, report, histories)


def track(output: Path, summaries: dict, histories: dict) -> None:
    import mlflow

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/tracking.db")
    mlflow.set_experiment("Multilingual semantic product search")
    with mlflow.start_run(run_name=output.name):
        metadata = read_json(output / "provenance.json")
        cfg = metadata["configuration"]
        mlflow.log_params({key: cfg[key] for key in ("seed", "device", "encoder", "reranker", "max_length",
                                                    "fusion_depth", "rerank_depth", "hnsw_ef_search")})
        mlflow.log_params({f"training.{key}": value for key, value in cfg["training"].items()})
        mlflow.log_param("dataset_sha256", metadata["data_sha256"])
        for path in output.iterdir():
            if path.is_file():
                mlflow.log_artifact(str(path))
        for split, rows in summaries.items():
            for row in rows:
                if row["slice"] != "all":
                    continue
                for key, value in row.items():
                    if isinstance(value, (int, float)):
                        metric = key.replace("@", "_at_")
                        mlflow.log_metric(f"{split}.{row['origin']}.{row['method']}.{metric}", value)
        for name, history in histories.items():
            mlflow.log_artifact(str(output / name / "history.json"), artifact_path=f"training/{name}")
            for entry in history["history"]:
                mlflow.log_metric(f"{name}.loss", entry["mean_loss"], step=entry["epoch"])
