from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.data.pipeline import FILES, prepare, read_json, write_json
from src.evaluation.protocol import configuration, load_protocol, sample_protocol
from src.models.encoder import BiEncoder
from src.retrieval.rankers import BM25, Reranker, Tfidf
from src.retrieval.vector import Dense, VectorIndex


def test_streamed_protocol_matches_in_memory_sampling():
    config = configuration(Path("configs/smoke.json"))
    path = Path(config["data"])
    assert load_protocol(path, config) == sample_protocol(read_json(path), config)


def test_prepare_valid_parquet_and_preserves_raw(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    entries = [{"product_locale": "us", "product_id": str(i), "product_title": title}
               for i, title in enumerate(("Headphones", "Garden hose", "Blue blanket", "Paper lamp"))]
    pq.write_table(pa.Table.from_pylist(entries), tmp_path / FILES["products"])
    examples = [{"product_locale": p["product_locale"], "product_id": p["product_id"],
                 "query": p["product_title"], "esci_label": "E", "small_version": 1} for p in entries]
    pq.write_table(pa.Table.from_pylist(examples), tmp_path / FILES["examples"])
    raw = {name: (tmp_path / name).read_bytes() for name in FILES.values()}
    manifest = tmp_path / "translations.json"
    write_json(manifest, [{"id": "hi-1", "source_query": "Paper lamp", "query": "कागज़ का लैंप",
                           "language": "hi", "method": "authored", "review_status": "author_checked"}])
    output = tmp_path / "derived" / "dataset.json"
    data = prepare(tmp_path, output, manifest, seed=42, revision="fixture")
    assert data["statistics"]["translations"]["included"] == 1
    assert data["statistics"]["languages"] == {"en": 4, "hi": 1}
    assert read_json(output) == data
    assert raw == {name: (tmp_path / name).read_bytes() for name in FILES.values()}


def test_index_round_trip(tmp_path):
    vectors = np.eye(3, dtype=np.float32)
    for kind in ("flat", "hnsw"):
        index = VectorIndex.build(vectors, ["a", "b", "c"], kind)
        path = tmp_path / f"{kind}.faiss"
        index.save(path)
        restored = VectorIndex.load(path)
        assert restored.index.d == 3
        assert restored.search(vectors[1], 3)[0].product_id == "b"
        assert restored.search(vectors[1], 3)[0].score == pytest.approx(1)
        with pytest.raises(ValueError):
            restored.search(np.ones(2), 1)


def test_encoder_dimensions(tmp_path, monkeypatch):
    from scripts.bootstrap_fixture import build

    repo = Path.cwd()
    fixture = tmp_path / "tests/fixtures"
    fixture.mkdir(parents=True)
    (fixture / "processed.json").write_bytes((repo / "tests/fixtures/processed.json").read_bytes())
    monkeypatch.chdir(tmp_path)
    build()
    model = BiEncoder("artifacts/fixture_models/encoder", "cpu", 24)
    vectors = model.encode_products(["wireless mouse", "electric kettle"])
    assert vectors.shape == (2, 32)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1, 1], atol=1e-5)
    assert model.encode_queries(["वायरलेस कीबोर्ड"]).shape == (1, 32)


def test_api_and_reranking():
    products = read_json(Path("tests/fixtures/processed.json"))["products"]
    bm25 = BM25(products)
    dense = Tfidf(products)
    assert dense.search("compact wireless keyboard", 1)[0].product_id == "us:p120"

    class Scorer:
        def predict(self, pairs, **kwargs):
            return [len(text) for _, text in pairs]

    reranker = Reranker(bm25, products, "", 2, "cpu", scorer=Scorer())
    assert len(reranker.search("wireless keyboard", 3)) == 3
    with TestClient(create_app(products, {"bm25": bm25, "tfidf": dense})) as client:
        assert client.get("/health").json()["methods"] == ["bm25", "tfidf"]
        payload = {"query": "wireless keyboard", "k": 2}
        result = client.post("/search", json=payload).json()
        assert result["results"][0]["product_id"] == "us:p120"
        assert result["latency_ms"] >= 0
        response = client.post("/compare", json={**payload, "right": "tfidf"})
        assert response.status_code == 200 and response.json()["right"]["method"] == "tfidf"
        assert client.post("/search", json={**payload, "method": "unknown"}).status_code == 422
        assert client.post("/search", json={"query": " !!! "}).status_code == 422
        assert client.post("/search", json={**payload, "k": 101}).status_code == 422
