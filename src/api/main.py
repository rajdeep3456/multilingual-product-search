"""FastAPI service with an injectable ranker registry for integration testing."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.data.pipeline import normalize, read_json, tokens
from src.evaluation.protocol import configuration, load_protocol
from src.retrieval.rankers import BM25, Tfidf


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    k: int = Field(default=10, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def valid_query(cls, value: str) -> str:
        value = normalize(value)
        if not tokens(value):
            raise ValueError("Query must contain searchable characters")
        return value


class SearchRequest(Query):
    method: str = "bm25"


class CompareRequest(Query):
    left: str = "bm25"
    right: str = "zero_shot"


def load_service():
    cfg = configuration(Path(os.environ.get("SEARCH_CONFIG", "configs/smoke.json")))
    _, products = load_protocol(Path(cfg["data"]), cfg)
    output = Path(cfg["output"])
    if (output / "provenance.json").exists():
        from src.evaluation.runner import all_rankers, provenance

        saved = read_json(output / "provenance.json")
        if provenance(cfg) != {key: saved[key] for key in ("configuration", "data_sha256")}:
            raise ValueError("Saved experiment does not match SEARCH_CONFIG")
        return products, all_rankers(cfg, products, output)
    return products, {"bm25": BM25(products), "tfidf": Tfidf(products)}


def create_app(products: list[dict] | None = None, rankers: dict | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(service: FastAPI):
        catalog, methods = load_service() if rankers is None else (products or [], rankers)
        service.state.products = {p["id"]: p for p in catalog}
        service.state.rankers = methods
        yield

    service = FastAPI(title="Multilingual Product Search", lifespan=lifespan)

    def search(query: Query, method: str) -> dict:
        engine = service.state.rankers.get(method)
        if engine is None:
            raise HTTPException(422, detail=f"Unknown or unavailable retrieval method: {method}")
        start = perf_counter()
        hits = engine.search(query.query, query.k)
        elapsed = (perf_counter() - start) * 1000
        results = []
        for hit in hits:
            product = service.state.products[hit.product_id]
            results.append({"product_id": hit.product_id, "title": product["title"],
                            "description": product["description"], "locale": product["locale"],
                            "score": hit.score})
        return {"method": method, "latency_ms": elapsed, "results": results}

    @service.get("/health")
    def health():
        return {"status": "ok", "methods": sorted(service.state.rankers),
                "catalog_size": len(service.state.products)}

    @service.post("/search")
    def search_products(request: SearchRequest):
        return search(request, request.method)

    @service.post("/compare")
    def compare(request: CompareRequest):
        return {"left": search(request, request.left), "right": search(request, request.right)}

    return service


app = create_app()
