
import numpy as np


def exact_search(query_embedding, embeddings, chunks, top_k=3):
    """
    Perform exact cosine similarity search over document chunk embeddings.

    Assumes both query and document embeddings are L2-normalized.

    Args:
        query_embedding: NumPy array of shape (1, D).
        embeddings: NumPy array of shape (N, D).
        chunks: List of chunk dictionaries aligned with embeddings.
        top_k: Maximum number of results to return.

    Returns:
        List of dictionaries containing the original chunk and similarity score.
    """

    # 1. Validate top_k
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # 2. Validate chunks
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    if not chunks:
        raise ValueError("chunks cannot be empty.")

    if not all(isinstance(chunk, dict) for chunk in chunks):
        raise TypeError("Every chunk must be a dictionary.")

    # 3. Validate embedding types
    if not isinstance(query_embedding, np.ndarray):
        raise TypeError("query_embedding must be a NumPy array.")

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("embeddings must be a NumPy array.")

    # 4. Validate embedding dimensions
    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError("query_embedding must have shape (1, D).")

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape (N, D).")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Number of embeddings must match number of chunks.")

    if embeddings.shape[0] == 0:
        raise ValueError("embeddings cannot be empty.")

    if query_embedding.shape[1] != embeddings.shape[1]:
        raise ValueError("Query and document embedding dimensions must match.")

    # 5. Validate finite values
    if not np.isfinite(query_embedding).all():
        raise ValueError("query_embedding contains non-finite values.")

    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contain non-finite values.")

    # 6. Validate L2 normalization
    query_norm = np.linalg.norm(query_embedding, axis=1)
    embedding_norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(query_norm, 1.0, atol=1e-5):
        raise ValueError("query_embedding must be L2-normalized.")

    if not np.allclose(embedding_norms, 1.0, atol=1e-5):
        raise ValueError("All document embeddings must be L2-normalized.")

    # 7. Calculate cosine similarity
    scores = np.dot(embeddings, query_embedding.T).flatten()

    # 8. Select Top-K indices
    k = min(top_k, len(scores))

    top_indices = np.argpartition(scores, -k)[-k:]

    # 9. Sort selected indices by descending similarity
    sorted_positions = np.argsort(scores[top_indices])[::-1]

    top_indices = top_indices[sorted_positions]

    # 10. Construct results while preserving chunk metadata
    results = [
        {
            "chunk": chunks[index],
            "score": float(scores[index])
        }
        for index in top_indices
    ]

    return results
