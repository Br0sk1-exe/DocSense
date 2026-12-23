
import numpy as np
import pytest
import torch
from App.embedder import embed_chunks
from unittest.mock import MagicMock, patch

from App.embedder import (
    load_embedding_model,
    generate_embeddings,
    MODEL_NAME
)


# --------------------------------------------------
# Mock model fixture
# --------------------------------------------------

@pytest.fixture
def mock_model():

    model = MagicMock()

    model.max_seq_length = 256
    model.get_sentence_embedding_dimension.return_value = 384

    # Mock tokenizer: return 10 tokens for ordinary text
    def tokenizer_side_effect(text, add_special_tokens=True):
        if len(text) > 1000:
            return {"input_ids": list(range(300))}
        return {"input_ids": list(range(10))}

    model.tokenizer.side_effect = tokenizer_side_effect

    # Mock encode: return normalized-looking vectors
    def encode_side_effect(texts, **kwargs):
        embeddings = np.ones((len(texts), 384), dtype=np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings

    model.encode.side_effect = encode_side_effect

    return model


# --------------------------------------------------
# Model loading tests
# --------------------------------------------------

@patch("App.embedder.SentenceTransformer")
@patch("App.embedder.torch.cuda.is_available")
def test_load_model_uses_cuda_when_available(
    mock_cuda,
    mock_sentence_transformer
):

    mock_cuda.return_value = True

    load_embedding_model()

    mock_sentence_transformer.assert_called_once_with(
        MODEL_NAME,
        device="cuda"
    )


@patch("App.embedder.SentenceTransformer")
@patch("App.embedder.torch.cuda.is_available")
def test_load_model_falls_back_to_cpu(
    mock_cuda,
    mock_sentence_transformer
):

    mock_cuda.return_value = False

    load_embedding_model()

    mock_sentence_transformer.assert_called_once_with(
        MODEL_NAME,
        device="cpu"
    )


# --------------------------------------------------
# Valid input tests
# --------------------------------------------------

def test_single_string_embedding(mock_model):

    embedding = generate_embeddings(
        "Machine learning is fascinating.",
        mock_model
    )

    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (1, 384)


def test_multiple_strings_embedding(mock_model):

    texts = ["Machine learning", "Deep learning", "AI"]

    embeddings = generate_embeddings(texts, mock_model)

    assert embeddings.shape == (3, 384)


def test_custom_batch_size(mock_model):

    generate_embeddings(
        ["Text one", "Text two"],
        mock_model,
        batch_size=16
    )

    assert mock_model.encode.call_args.kwargs["batch_size"] == 16


def test_embeddings_are_normalized(mock_model):

    embeddings = generate_embeddings(
        ["Machine learning", "Deep learning"],
        mock_model
    )

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0)


# --------------------------------------------------
# Empty input tests
# --------------------------------------------------

def test_empty_string_is_filtered(mock_model):

    embeddings = generate_embeddings(
        ["", "Machine learning", "   "],
        mock_model
    )

    assert embeddings.shape == (1, 384)


def test_empty_list_raises_error(mock_model):

    with pytest.raises(ValueError):
        generate_embeddings([], mock_model)


def test_all_empty_strings_raise_error(mock_model):

    with pytest.raises(ValueError):
        generate_embeddings(["", "   ", "\n"], mock_model)


# --------------------------------------------------
# Invalid input tests
# --------------------------------------------------

def test_integer_input_raises_type_error(mock_model):

    with pytest.raises(TypeError):
        generate_embeddings(123, mock_model)


def test_mixed_input_types_raise_type_error(mock_model):

    with pytest.raises(TypeError):
        generate_embeddings(["Machine learning", 123], mock_model)


def test_invalid_batch_size_raises_error(mock_model):

    with pytest.raises(ValueError):
        generate_embeddings(["Machine learning"], mock_model, batch_size=0)


# --------------------------------------------------
# Long input tests
# --------------------------------------------------

def test_long_text_generates_warning(mock_model):

    long_text = "word " * 300

    with pytest.warns(UserWarning, match="truncated"):
        generate_embeddings(long_text, mock_model)


# --------------------------------------------------
# Real model integration test
# --------------------------------------------------

@pytest.mark.integration
def test_real_model_single_string():

    model = load_embedding_model()

    embedding = generate_embeddings(
        "Machine learning enables computers to learn.",
        model
    )

    assert embedding.shape == (
        1,
        model.get_embedding_dimension()
    )

    assert np.isclose(np.linalg.norm(embedding[0]), 1.0, atol=1e-5)

def test_embed_chunks_preserves_alignment(mock_model):

    chunks = [
        {"chunk_id": 0, "text": "Machine learning"},
        {"chunk_id": 1, "text": "   "},
        {"chunk_id": 2, "text": "Deep learning"}
    ]

    valid_chunks, embeddings = embed_chunks(chunks, mock_model)

    assert [chunk["chunk_id"] for chunk in valid_chunks] == [0, 2]
    assert embeddings.shape == (2, 384)


def test_embed_chunks_preserves_original_metadata(mock_model):

    chunks = [
        {
            "chunk_id": 5,
            "text": "Neural networks learn patterns.",
            "source_pages": [2, 3],
            "section": "Deep Learning",
            "word_count": 120
        }
    ]

    valid_chunks, embeddings = embed_chunks(chunks, mock_model)

    assert valid_chunks == chunks
    assert embeddings.shape == (1, 384)


def test_embed_chunks_rejects_empty_list(mock_model):

    with pytest.raises(ValueError):
        embed_chunks([], mock_model)


def test_embed_chunks_rejects_missing_text(mock_model):

    with pytest.raises(ValueError):
        embed_chunks([{"chunk_id": 1}], mock_model)


def test_embed_chunks_rejects_invalid_chunk_type(mock_model):

    with pytest.raises(TypeError):
        embed_chunks(["not a dictionary"], mock_model)


def test_embed_chunks_rejects_all_empty_chunks(mock_model):

    chunks = [
        {"chunk_id": 0, "text": ""},
        {"chunk_id": 1, "text": "   "}
    ]

    with pytest.raises(ValueError):
        embed_chunks(chunks, mock_model)