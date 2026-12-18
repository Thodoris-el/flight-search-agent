"""Shared embedding model for destination indexing and query retrieval."""

from functools import lru_cache


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_destination_query(description: str) -> list[float]:
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a non-empty string")
    embedding = get_embedding_model().encode(description.strip(), normalize_embeddings=True)
    return [float(value) for value in embedding]
