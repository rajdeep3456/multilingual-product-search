"""Export vector and raster plots from recorded results."""
from pathlib import Path

from src.data.pipeline import read_json


def figures(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in read_json(output / "test_summary.json") if r["slice"] == "all"]
    for origin in sorted({row["origin"] for row in rows}):
        values = [row for row in rows if row["origin"] == origin]
        labels = [row["method"].replace("_", " ") for row in values]
        relevance = [row["ndcg@10"] for row in values]
        latencies = [row["p95_latency_ms"] for row in values]
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        positions = list(range(len(values)))
        left.barh(positions, relevance, color="#15616d")
        if all("ndcg@10_ci95" in row for row in values):
            intervals = [row["ndcg@10_ci95"] for row in values]
            for position, (lo, hi) in zip(positions, intervals):
                left.plot([lo, hi], [position, position], color="#25282b", lw=1.6, marker="|")
        left.set(yticks=positions, yticklabels=labels, xlabel="NDCG@10", xlim=(0, 1))
        right.barh(positions, latencies, color="#d18037")
        right.set(yticks=positions, yticklabels=[], xlabel="P95 latency (ms, log scale)", xscale="log")
        for axis in (left, right):
            axis.invert_yaxis()
            axis.set_axisbelow(True)
            axis.grid(axis="x", alpha=0.2)
        fig.suptitle(f"{origin.capitalize()} queries · n={values[0]['n']}")
        for extension in ("pdf", "png"):
            fig.savefig(output / f"quality_latency_{origin}.{extension}", dpi=240, bbox_inches="tight")
        plt.close(fig)
