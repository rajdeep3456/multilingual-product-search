"""Explicit negatives plus masked in-batch negatives for bi-encoder training."""
import random
from pathlib import Path

from src.data.pipeline import BINARY, GAINS, normalize, write_json


def known_relevant(rows: list[dict]) -> dict[str, set[str]]:
    known = {}
    for row in rows:
        key = normalize(row["query"]).casefold()
        known.setdefault(key, set()).update(pid for pid, label in row["qrels"].items() if GAINS[label] > 0)
    return known


def sample_negatives(row: dict, excluded: set[str], pool: list[str], rng: random.Random,
                     mined: list[str] | None = None) -> str | None:
    if mined is not None:
        for pid in mined:
            if pid not in excluded:
                return pid
    for _ in range(min(64, len(pool))):
        pid = rng.choice(pool)
        if pid not in excluded:
            return pid
    available = [pid for pid in pool if pid not in excluded]
    return rng.choice(available) if available else None


def select_rows(rows: list[dict], limit: int, seed: int) -> list[dict]:
    eligible = sorted((row for row in rows if row["split"] == "train" and row["origin"] == "original"
                       and any(label in BINARY for label in row["qrels"].values())),
                      key=lambda row: row["id"])
    random.Random(seed).shuffle(eligible)
    return eligible[:limit] if limit else eligible


def train(model, rows: list[dict], products: list[dict], settings: dict, output: Path, miners=()) -> dict:
    import torch
    from sentence_transformers.util import batch_to_device
    from torch.nn import functional as F

    strategy = settings["strategy"]
    if strategy not in {"random", "hard"} or (strategy == "hard" and not miners):
        raise ValueError("Hard sampling requires one or more mining rankers")
    positive_settings = ("batch_size", "epochs", "temperature", "learning_rate", "mining_depth")
    if any(settings[key] <= 0 for key in positive_settings) or settings["limit"] < 0:
        raise ValueError("Training parameters must be positive and the subset limit cannot be negative")
    seed = settings["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    positive_rng = random.Random(seed)
    negative_rng = random.Random(seed + 1)
    shuffle_rng = random.Random(seed + 2)
    text = {p["id"]: p["text"] for p in products}
    known = known_relevant(rows)
    selected = select_rows(rows, settings["limit"], seed)
    pool = sorted(text)
    records = []
    mining_counts = {"retrieved": 0, "fallback": 0, "judged_irrelevant": 0, "unjudged": 0}
    for row in selected:
        excluded = known[row["query"].casefold()]
        positives = sorted(pid for pid, label in row["qrels"].items() if label in BINARY)
        candidates = None
        if strategy == "hard":
            rankings = [miner.search(row["query"], settings["mining_depth"]) for miner in miners]
            from src.retrieval.rankers import reciprocal_rank_fusion

            fused = reciprocal_rank_fusion(rankings, settings["mining_depth"] * len(miners))
            candidates = [hit.product_id for hit in fused]
        positive = positive_rng.choice(positives)
        negative = sample_negatives(row, excluded, pool, negative_rng, candidates)
        if negative is not None:
            mining_counts["retrieved" if candidates and negative in candidates else "fallback"] += 1
            mining_counts["judged_irrelevant" if row["qrels"].get(negative) == "I" else "unjudged"] += 1
            records.append((row["query"], positive, negative, excluded))
    if not records:
        raise ValueError("No eligible contrastive training triples")

    encoder = model.model
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=settings["learning_rate"])
    history = []
    batch_size = settings["batch_size"]

    def run_encoder(values):
        preprocess = getattr(encoder, "preprocess", encoder.tokenize)
        batch = batch_to_device(preprocess(values), encoder.device)
        return F.normalize(encoder(batch)["sentence_embedding"], dim=-1)

    for epoch in range(settings["epochs"]):
        encoder.train()
        shuffle_rng.shuffle(records)
        loss_sum = 0.0
        for offset in range(0, len(records), batch_size):
            batch = records[offset:offset + batch_size]
            queries, positives, negatives, exclusions = zip(*batch)
            ids = positives + negatives
            q = run_encoder(list(queries))
            p = run_encoder([text[pid] for pid in ids])
            logits = (q @ p.T) / settings["temperature"]
            mask = torch.tensor([[pid in excluded and col != row for col, pid in enumerate(ids)]
                                 for row, excluded in enumerate(exclusions)], device=logits.device)
            targets = torch.arange(len(batch), device=logits.device)
            loss = F.cross_entropy(logits.masked_fill(mask, float("-inf")), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        history.append({"epoch": epoch + 1, "mean_loss": loss_sum / len(records)})
    encoder.save_pretrained(str(output / "model"))
    result = {"settings": settings, "training_queries": len(records), "negative_counts": mining_counts,
              "history": history}
    write_json(output / "history.json", result)
    return result
