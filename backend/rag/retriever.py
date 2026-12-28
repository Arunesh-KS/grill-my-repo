from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from backend.rag.indexer import (
    COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    build_session_filter,
    get_dense_model,
    get_qdrant_client,
    get_sparse_model,
    to_dense_list,
    to_sparse_vector,
)

SearchMode = Literal["hybrid", "dense", "sparse"]


@dataclass
class RetrievedChunk:
    chunk_id: str
    score: float
    file_path: str
    language: str
    symbol_name: str
    symbol_type: str
    parent_name: str | None
    start_line: int
    end_line: int
    raw_code: str


def _to_retrieved_chunks(points: list[models.ScoredPoint]) -> list[RetrievedChunk]:
    results: list[RetrievedChunk] = []
    for pt in points:
        payload = pt.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=str(pt.id),
                score=float(pt.score),
                file_path=str(payload.get("file_path", "")),
                language=str(payload.get("language", "")),
                symbol_name=str(payload.get("symbol_name", "")),
                symbol_type=str(payload.get("symbol_type", "")),
                parent_name=payload.get("parent_name"),
                start_line=int(payload.get("start_line", 0)),
                end_line=int(payload.get("end_line", 0)),
                raw_code=str(payload.get("raw_code", "")),
            )
        )
    return results


def search_code(
    query: str,
    session_id: str,
    top_k: int = 5,
    mode: SearchMode = "hybrid",
    candidate_limit: int = 20,
    client: QdrantClient | None = None,
) -> list[RetrievedChunk]:
    """Search indexed AST code chunks for one session using hybrid (RRF), dense, or sparse BM25."""
    cleaned = query.strip()
    if not cleaned:
        return []

    qdrant = client or get_qdrant_client()
    if not qdrant.collection_exists(COLLECTION_NAME):
        return []

    session_filter = build_session_filter(session_id)

    if mode == "dense":
        d_vec = to_dense_list(next(get_dense_model().embed([cleaned])))
        response = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=d_vec,
            using=DENSE_VECTOR_NAME,
            query_filter=session_filter,
            limit=top_k,
            with_payload=True,
        )
        return _to_retrieved_chunks(response.points)

    if mode == "sparse":
        # Use query_embed() for BM25 queries (skips document-style TF weighting)
        s_vec = to_sparse_vector(next(get_sparse_model().query_embed([cleaned])))
        if not s_vec.indices:
            return []
        response = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=s_vec,
            using=SPARSE_VECTOR_NAME,
            query_filter=session_filter,
            limit=top_k,
            with_payload=True,
        )
        return _to_retrieved_chunks(response.points)

    # Default: Hybrid = Dense prefetch + BM25 sparse prefetch merged via Reciprocal Rank Fusion (RRF)
    d_vec = to_dense_list(next(get_dense_model().embed([cleaned])))
    s_vec = to_sparse_vector(next(get_sparse_model().query_embed([cleaned])))

    if not s_vec.indices:
        # Pure punctuation / stopword query fallback: run dense-only instead of sending empty sparse vec
        return search_code(cleaned, session_id, top_k=top_k, mode="dense", client=qdrant)

    prefetch_limit = max(top_k, candidate_limit)
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=d_vec,
                using=DENSE_VECTOR_NAME,
                filter=session_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=s_vec,
                using=SPARSE_VECTOR_NAME,
                filter=session_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return _to_retrieved_chunks(response.points)