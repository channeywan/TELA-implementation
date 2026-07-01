from __future__ import annotations

from typing import Iterable, Sequence
from sentence_transformers import SentenceTransformer
import hnswlib
import numpy as np


def choose_device(preferred_device: str | None = None) -> str | None:
    """Return a sentence-transformers device name, preferring CUDA when available."""
    if preferred_device:
        return preferred_device
    try:
        import torch
    except ImportError:
        return None
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding_model(
    model_name: str ,
    device: str | None = None,
):
    selected_device = choose_device(device)
    if selected_device is None:
        return SentenceTransformer(model_name)
    return SentenceTransformer(model_name, device=selected_device,local_files_only=True,)


def format_passages(raw_texts: Iterable[object]) -> list[str]:
    return [f"passage: {'' if text is None else str(text)}" for text in raw_texts]


def format_queries(raw_texts: Iterable[object]) -> list[str]:
    return [f"query: {'' if text is None else str(text)}" for text in raw_texts]


def embed_texts(
    raw_texts: Sequence[object],
    model_name: str = "intfloat/multilingual-e5-small",
    batch_size: int = 512,
    normalize_embeddings: bool = True,
    show_progress_bar: bool = True,
    device: str | None = None,
) -> tuple[np.ndarray, object]:
    """Embed descriptions with the E5 passage prefix and return (embeddings, model)."""
    model = load_embedding_model(model_name=model_name, device=device)
    embeddings = model.encode(
        format_passages(raw_texts),
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=show_progress_bar,
    )
    return np.asarray(embeddings, dtype=np.float32), model


def build_hnsw_index(
    embeddings: np.ndarray,
    space: str = "cosine",
    ef_construction: int = 200,
    m: int = 32,
    ef_search: int = 50,
):
    """Build and return a hnswlib index over the given embeddings."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape={embeddings.shape}")
    index = hnswlib.Index(space=space, dim=embeddings.shape[1])
    index.init_index(
        max_elements=len(embeddings),
        ef_construction=ef_construction,
        M=m,
    )
    index.add_items(embeddings, np.arange(len(embeddings)))
    index.set_ef(ef_search)
    return index


def query_embedding_neighbors(index, embeddings: np.ndarray, top_k: int = 20):
    """Query nearest neighbors for each embedding in embeddings."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if len(embeddings) == 0:
        return np.empty((0, 0), dtype=int), np.empty((0, 0), dtype=np.float32)
    top_k = min(top_k, len(embeddings))
    labels, distances = index.knn_query(embeddings, k=top_k)
    return labels, distances


def search_text(
    query_text: str,
    model,
    index,
    raw_texts: Sequence[str],
    top_k: int = 5,
) -> list[dict[str, object]]:
    query_vector = model.encode(format_queries([query_text]), normalize_embeddings=True)
    labels, distances = index.knn_query(np.asarray(query_vector, dtype=np.float32), k=top_k)
    results = []
    for idx, distance in zip(labels[0], distances[0]):
        results.append(
            {
                "id": int(idx),
                "cosine_similarity": float(1.0 - distance),
                "text": raw_texts[int(idx)],
            }
        )
    return results


