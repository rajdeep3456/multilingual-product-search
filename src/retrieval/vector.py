"""Persistent FAISS indexes over L2-normalized product embeddings."""
import tempfile
from pathlib import Path

from src.data.pipeline import read_json, write_json
from src.retrieval.rankers import Hit


class VectorIndex:
    def __init__(self, index, ids: list[str]):
        if index.ntotal != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Index size and unique product IDs must match")
        self.index, self.ids = index, ids

    @classmethod
    def build(cls, vectors, ids: list[str], kind: str = "flat", neighbors: int = 32,
              ef_construction: int = 100, ef_search: int = 128):
        import faiss
        import numpy as np

        vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if vectors.ndim != 2 or not all(vectors.shape) or not np.isfinite(vectors).all():
            raise ValueError("Expected a nonempty finite embedding matrix")
        faiss.normalize_L2(vectors)
        dimension = vectors.shape[1]
        if kind == "flat":
            index = faiss.IndexFlatIP(dimension)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dimension, neighbors, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = ef_construction
            index.hnsw.efSearch = ef_search
        else:
            raise ValueError(f"Unknown FAISS index {kind}")
        index.add(vectors)
        return cls(index, ids)

    def search(self, vector, k: int) -> list[Hit]:
        import faiss
        import numpy as np

        if k <= 0 or not self.ids:
            return []
        vector = np.array(vector, dtype=np.float32, order="C", copy=True).reshape(1, -1)
        if vector.shape[1] != self.index.d or not np.isfinite(vector).all():
            raise ValueError("Query embedding has the wrong dimension or contains nonfinite values")
        faiss.normalize_L2(vector)
        scores, positions = self.index.search(vector, min(k, len(self.ids)))
        return sorted((Hit(self.ids[position], float(score)) for score, position in
                       zip(scores[0], positions[0]) if position >= 0),
                      key=lambda hit: (-hit.score, hit.product_id))

    def save(self, path: Path) -> None:
        import faiss

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            faiss.write_index(self.index, str(temporary))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        write_json(path.with_suffix(".ids.json"), self.ids)

    @classmethod
    def load(cls, path: Path):
        import faiss

        return cls(faiss.read_index(str(path)), read_json(path.with_suffix(".ids.json")))


class Dense:
    def __init__(self, encoder, index: VectorIndex):
        self.encoder, self.index = encoder, index

    def search(self, query: str, k: int) -> list[Hit]:
        return self.index.search(self.encoder.encode_queries([query])[0], k)
