
import torch
import numpy as np
import warnings

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():
    """
    Load the embedding model once, using GPU if available.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    return model


def generate_embeddings(texts, model, batch_size=32):
    """
    Generate normalized embeddings for a string or list of strings.

    Empty strings are filtered out.
    Returns a 2D NumPy array of shape (N, embedding_dimension).
    """

    # Validate batch size
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    # Normalize input into a list
    if isinstance(texts, str):
        texts = [texts]

    elif not isinstance(texts, list):
        raise TypeError("Input must be a string or a list of strings.")

    if not texts:
        raise ValueError("Input cannot be an empty list.")

    # Validate text types
    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every item in texts must be a string.")

    # Filter empty strings while preserving original order
    indexed_texts = [
        (index, text)
        for index, text in enumerate(texts)
        if text.strip()
    ]

    if not indexed_texts:
        raise ValueError("All input texts are empty.")

    valid_texts = [text for _, text in indexed_texts]

    # Check token counts before encoding
    token_counts = [
        len(model.tokenizer(text, add_special_tokens=True)["input_ids"])
        for text in valid_texts
    ]

    for (original_index, _), token_count in zip(indexed_texts, token_counts):
        if token_count > model.max_seq_length:
            warnings.warn(
                f"Input at index {original_index} has {token_count} tokens. "
                f"It will be truncated to {model.max_seq_length} tokens.",
                UserWarning
            )

    # Generate normalized embeddings
    embeddings = model.encode(
        valid_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings


def embed_chunks(chunks, model, batch_size=32):
    """
    Generate embeddings for document chunks.

    Returns:
        valid_chunks: Original chunk dictionaries containing valid text.
        embeddings: NumPy array where row i corresponds to valid_chunks[i].
    """

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    if not chunks:
        raise ValueError("chunks cannot be empty.")

    # Validate chunk structure
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Every chunk must be a dictionary.")

        if "text" not in chunk:
            raise ValueError("Every chunk must contain a 'text' field.")

        if not isinstance(chunk["text"], str):
            raise TypeError("Chunk text must be a string.")

    # Filter chunks containing empty text
    valid_chunks = [
        chunk for chunk in chunks
        if chunk["text"].strip()
    ]

    if not valid_chunks:
        raise ValueError("No chunks contain valid text.")

    texts = [chunk["text"] for chunk in valid_chunks]

    # Generate embeddings
    embeddings = generate_embeddings(
        texts,
        model,
        batch_size=batch_size
    )

    return valid_chunks, embeddings
