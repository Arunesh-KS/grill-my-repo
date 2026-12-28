from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from backend.config import settings
from backend.ingestion.ast_chunker import CodeChunk, chunk_repository

COLLECTION_NAME = "grill_code_chunks"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
UPSERT_BATCH_SIZE = 64


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Reuse one pooled HTTP client per Python process."""
    return QdrantClient(url=settings.qdrant_url)


@lru_cache(maxsize=1)
def get_dense_model() -> TextEmbedding:
    """Load the local ONNX dense embedding model once (~100-130 MB download on first run)."""
    return TextEmbedding(model_name=DENSE_MODEL_NAME)


@lru_cache(maxsize=1)
def get_sparse_model() -> SparseTextEmbedding:
    """Load the local BM25 sparse tokenizer/encoder once."""
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def to_dense_list(dense_embedding: Any) -> list[float]:
    raw = dense_embedding.tolist() if hasattr(dense_embedding, "tolist") else list(dense_embedding)
    return [float(x) for x in raw]


def to_sparse_vector(sparse_embedding: Any) -> models.SparseVector:
    raw_indices = sparse_embedding.indices
    raw_values = sparse_embedding.values
    indices_list = raw_indices.tolist() if hasattr(raw_indices, "tolist") else list(raw_indices)
    values_list = raw_values.tolist() if hasattr(raw_values, "tolist") else list(raw_values)
    return models.SparseVector(
        indices=[int(i) for i in indices_list],
        values=[float(v) for v in values_list],
    )


def detect_dense_dim() -> int:
    """Measure vector size dynamically so swapping embedding models avoids hardcoded mismatch."""
    sample = next(get_dense_model().embed(["dimension probe"]))
    return len(to_dense_list(sample))


def build_session_filter(session_id: str) -> models.Filter:
    """Mandatory tenant filter keeping searches and deletes scoped to one repo session."""
    return models.Filter(
        must=[
            models.FieldCondition(
                key="session_id",
                match=models.MatchValue(value=session_id),
            )
        ]
    )


def ensure_collection(client: QdrantClient) -> None:
    """Create the hybrid collection and session_id KEYWORD payload index if missing."""
    if not client.collection_exists(COLLECTION_NAME):
        dim = detect_dense_dim()
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                # FastEmbed Qdrant/bm25 sends TF weights; Modifier.IDF lets Qdrant compute live IDF.
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    info = client.get_collection(COLLECTION_NAME)
    if "session_id" not in (info.payload_schema or {}):
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="session_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def delete_session_chunks(client: QdrantClient, session_id: str) -> None:
    """Delete every indexed chunk belonging to one session before re-indexing."""
    if not client.collection_exists(COLLECTION_NAME):
        return
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(filter=build_session_filter(session_id)),
        wait=True,
    )


def count_session_chunks(client: QdrantClient, session_id: str) -> int:
    if not client.collection_exists(COLLECTION_NAME):
        return 0
    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=build_session_filter(session_id),
        exact=True,
    )
    return int(result.count)


def index_chunks(
    chunks: list[CodeChunk],
    session_id: str,
    replace_existing: bool = True,
    client: QdrantClient | None = None,
) -> int:
    """Embed AST chunks (Dense + BM25 sparse) and upsert them into Qdrant."""
    qdrant = client or get_qdrant_client()

    if not chunks:
        if replace_existing:
            delete_session_chunks(qdrant, session_id)
        return 0

    ensure_collection(qdrant)

    if replace_existing:
        delete_session_chunks(qdrant, session_id)

    dense_model = get_dense_model()
    sparse_model = get_sparse_model()

    total_upserted = 0
    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch = chunks[start : start + UPSERT_BATCH_SIZE]
        texts = [c.embed_text for c in batch]

        dense_vectors = list(dense_model.embed(texts))
        sparse_vectors = list(sparse_model.embed(texts))

        points: list[models.PointStruct] = []
        for chunk, d_vec, s_vec in zip(batch, dense_vectors, sparse_vectors):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        DENSE_VECTOR_NAME: to_dense_list(d_vec),
                        SPARSE_VECTOR_NAME: to_sparse_vector(s_vec),
                    },
                    payload={
                        "session_id": chunk.session_id,
                        "file_path": chunk.file_path,
                        "language": chunk.language,
                        "symbol_name": chunk.symbol_name,
                        "symbol_type": chunk.symbol_type,
                        "parent_name": chunk.parent_name,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "line_count": chunk.line_count,
                        # Stored raw (no embed_text header) for clean UI highlighting & prompts
                        "raw_code": chunk.raw_code,
                    },
                )
            )

        qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        total_upserted += len(points)

    return total_upserted


def index_repository(
    local_repo_path: Path,
    source_files: Iterable[str],
    session_id: str,
    replace_existing: bool = True,
    client: QdrantClient | None = None,
) -> int:
    """End-to-end helper: AST-chunk a cloned repo and index it into Qdrant."""
    chunks = chunk_repository(local_repo_path, source_files, session_id=session_id)
    return index_chunks(
        chunks,
        session_id=session_id,
        replace_existing=replace_existing,
        client=client,
    )