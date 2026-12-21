"""Ranking metrics and source-query clustered percentile bootstrap."""
import math
import random
from collections import Counter, defaultdict
from statistics import mean

from src.data.pipeline import BINARY, GAINS, tokens


def scores(ranking: list[str], qrels: dict[str, str]) -> dict[str, float]:
    ranking = list(dict.fromkeys(ranking))
    relevant = {pid for pid, label in qrels.items() if label in BINARY}
    grades = [GAINS.get(qrels.get(pid), 0) for pid in ranking]
    ideal = sorted((GAINS[label] for label in qrels.values()), reverse=True)

    def dcg(values: list[int], k: int) -> float:
        return sum((2**gain - 1) / math.log2(position + 2) for position, gain in enumerate(values[:k]))

    return {
        **{f"ndcg@{k}": dcg(grades, k) / (dcg(ideal, k) or 1) for k in (5, 10)},
        "mrr@10": next((1 / i for i, pid in enumerate(ranking[:10], 1) if pid in relevant), 0.0),
        **{f"recall@{k}": len(relevant.intersection(ranking[:k])) / (len(relevant) or 1) for k in (10, 100)},
        "precision@10": len(relevant.intersection(ranking[:10])) / 10,
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def aggregate(rows: list[dict], repetitions: int, seed: int) -> dict:
    if not rows:
        return {"n": 0}
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["source_id"]].append(row)
    groups = list(clusters.values())
    rng = random.Random(seed)
    metrics = rows[0]["metrics"]
    output = {"n": len(rows), "source_queries": len(groups),
              **{metric: mean(row["metrics"][metric] for row in rows) for metric in metrics},
              "mean_latency_ms": mean(row["latency_ms"] for row in rows),
              "p95_latency_ms": percentile([row["latency_ms"] for row in rows], 0.95)}
    for metric in ("ndcg@5", "ndcg@10", "mrr@10", "recall@10", "recall@100", "precision@10"):
        if repetitions <= 0:
            break
        rng.seed(seed)
        totals = [(sum(row["metrics"][metric] for row in group), len(group)) for group in groups]
        estimates = []
        for _ in range(repetitions):
            sample = rng.choices(totals, k=len(totals))
            estimates.append(sum(value for value, _ in sample) / sum(count for _, count in sample))
        output[f"{metric}_ci95"] = [percentile(estimates, 0.025), percentile(estimates, 0.975)]
    return output


def term_frequency(training: list[dict]) -> Counter:
    return Counter(term for row in training if row["split"] == "train" for term in set(tokens(row["query"])))


def slices(row: dict, frequencies: Counter, rare_max: int) -> list[str]:
    terms = tokens(row["query"])
    return [
        "language/" + row["language"],
        "length/" + ("short" if len(terms) <= 3 else "long"),
        "terms/" + ("rare" if any(frequencies[t] <= rare_max for t in terms) else "frequent"),
        "code_mixed/" + ("yes" if row["language"] == "hinglish" else "no_known_variant"),
        "spelling/" + ("yes" if row.get("spelling_variant") else "no_known_variant"),
    ]
