from pathlib import Path
import random

from src.data.pipeline import GAINS, add_translations, clean, identify, normalize, read_json, split_queries, tokens
from src.evaluation.metrics import aggregate, scores
from src.evaluation.protocol import configuration, sample_protocol
from src.retrieval.rankers import BM25, Hit, Hybrid, reciprocal_rank_fusion
from src.training.contrastive import known_relevant, sample_negatives


def test_clean_deduplicates_and_drops_conflicts():
    products = [{"product_locale": "us", "product_id": "p", "product_title": "  Café "},
                {"product_locale": "us", "product_id": "q", "product_description": " backup "}]
    pair = {"query": " Cafe\u0301 ", "product_locale": "us", "product_id": "p", "esci_label": "E"}
    result = clean(products, [pair, pair, {**pair, "esci_label": "I"},
                              {**pair, "product_id": "q"}, {**pair, "query": "  "}])
    assert result["products"][0]["description"] == ""
    assert result["products"][1]["title"] == "backup"
    assert result["queries"][0]["qrels"] == {"us:q": "E"}
    assert result["statistics"]["duplicate_examples"] == 1
    assert result["statistics"]["invalid_examples"] == 1
    assert result["conflicts"][0]["labels"] == ["E", "I"]


def test_grouped_split_and_translation():
    queries = [{"id": str(i), "query": q, "qrels": {"p": "E"}, "locale": "us",
                "language": "en", "origin": "original"}
               for i, q in enumerate(["Tennis shoes", " TENNIS shoes ", "Lamp", "Café", "Mouse"])]
    split_queries(queries, 7, {"tennis shoes"})
    assert queries[0]["split"] == queries[1]["split"] == "test"
    assert {q["split"] for q in queries} == {"train", "validation", "test"}
    result = add_translations(queries, [{"id": "v", "source_query": "Tennis shoes", "query": "टेनिस जूते",
                                         "language": "hi", "method": "fixture", "review_status": "author_checked"}])
    assert result == {"included": 1}
    assert queries[-1]["split"] == "test" and queries[-1]["qrels"] == {"p": "E"}


def test_normalization_preserves_script():
    assert normalize(" cafe\u0301 ") == "café"
    assert tokens("हिंदी जूते USB-C") == ["हिंदी", "जूते", "usb", "c"]
    assert identify("電気ケトル") == "ja"
    assert identify("sin cable", "es") == "es"
    assert identify("bina taar", documented="hinglish") == "hinglish"


def test_negative_sampling_excludes_substitutes_and_complements():
    row = {"query": "shoes", "qrels": {"a": "E", "b": "S", "c": "C", "d": "I"}}
    excluded = known_relevant([row])["shoes"]
    assert excluded == {"a", "b", "c"}
    assert sample_negatives(row, excluded, list("abcd"), random.Random(42), list("cbad")) == "d"
    assert sample_negatives(row, excluded, list("abcd"), random.Random(42)) == "d"
    assert sample_negatives(row, excluded, list("abc"), random.Random(42)) is None


def test_rrf():
    best = reciprocal_rank_fusion([[Hit("a", 200), Hit("b", 50)], [Hit("c", 1), Hit("b", 0)]], 3)
    assert [hit.product_id for hit in best] == ["b", "a", "c"]


def test_metrics_and_confidence_interval():
    assert GAINS == {"E": 3, "S": 2, "C": 1, "I": 0}
    qrels = {"a": "E", "b": "S", "c": "C", "d": "I"}
    ranking = scores(["c", "b", "a", "a"], qrels)
    assert 0 < ranking["ndcg@10"] < 1
    assert ranking["precision@10"] == 0.2
    assert ranking["recall@100"] == 1
    assert ranking["mrr@10"] == 0.5
    row = {"source_id": "q", "latency_ms": 2, "metrics": ranking}
    summary = aggregate([row, row], 5, 42)
    assert summary["ndcg@10_ci95"] == [ranking["ndcg@10"]] * 2
    assert summary["source_queries"] == 1


def test_fixture_protocol():
    cfg = configuration(Path("configs/smoke.json"))
    rows, products = sample_protocol(read_json(Path(cfg["data"])), cfg)
    assert {q["language"] for q in rows} == {"en", "es", "ja", "hi", "hinglish"}
    assert all(q["split"] == "test" for q in rows if q["origin"] == "derived")
    ranker = BM25(products)
    assert ranker.search("wireless keyboard", 3)[0].product_id == "us:p120"
    assert Hybrid(ranker, ranker, 2, 60).search("wireless keyboard", 3)[0].product_id == "us:p120"
