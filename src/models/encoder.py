"""Shared-weight query and product encoder."""
class BiEncoder:
    def __init__(self, model: str, device: str, max_length: int, revision: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device, revision=revision)
        self.model.max_seq_length = max_length

    def encode_queries(self, queries: list[str], batch_size: int = 64):
        return self._encode(queries, batch_size)

    def encode_products(self, products: list[str], batch_size: int = 64):
        return self._encode(products, batch_size)

    def _encode(self, values: list[str], batch_size: int):
        return self.model.encode(values, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
