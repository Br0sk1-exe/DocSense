
import numpy as np
import pytest

from App.retriever import exact_search


@pytest.fixture
def sample_data():

    # Three normalized document embeddings
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.6, 0.8, 0.0],
        [0.0, 0.0, 1.0]
    ])

    # Query points entirely in the first dimension
    query_embedding = np.array([
        [1.0, 0.0, 0.0]
    ])

    chunks = [
        {
            "chunk_id": 1,
            "text": "Chunk about topic A",
            "section": "Section A",
            "source_pages": [1]
        },
        {
            "chunk_id": 2,
            "text": "Chunk about topic B",
            "section": "Section B",
            "source_pages": [2]
        },
        {
            "chunk_id": 3,
            "text": "Chunk about topic C",
            "section": "Section C",
            "source_pages": [3]
        },
        {
            "chunk_id": 4,
            "text": "Chunk about topic D",
            "section": "Section D",
            "source_pages": [4]
        }
    ]

    return query_embedding, embeddings, chunks


# --------------------------------------------------
# 1. Basic retrieval and ranking
# --------------------------------------------------

def test_exact_search_returns_correct_ranking(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=3
    )

    actual_ids = [
        result["chunk"]["chunk_id"]
        for result in results
    ]

    assert actual_ids[:2] == [1, 3]
    assert actual_ids[2] in [2, 4]


def test_exact_search_returns_correct_scores(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=3
    )

    expected_scores = [1.0, 0.6, 0.0]

    actual_scores = [
        result["score"]
        for result in results
    ]

    assert np.allclose(actual_scores, expected_scores)


# --------------------------------------------------
# 2. Top-K behavior
# --------------------------------------------------

def test_exact_search_returns_only_top_k_results(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=2
    )

    assert len(results) == 2


def test_exact_search_returns_all_results_when_k_is_larger(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=10
    )

    assert len(results) == len(chunks)


def test_exact_search_returns_all_results_when_k_equals_count(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=4
    )

    assert len(results) == 4


# --------------------------------------------------
# 3. Chunk metadata alignment
# --------------------------------------------------

def test_exact_search_preserves_original_chunk_metadata(sample_data):

    query, embeddings, chunks = sample_data

    results = exact_search(
        query,
        embeddings,
        chunks,
        top_k=2
    )

    assert results[0]["chunk"] is chunks[0]
    assert results[1]["chunk"] is chunks[2]

    assert results[0]["chunk"]["source_pages"] == [1]
    assert results[1]["chunk"]["section"] == "Section C"


def test_exact_search_does_not_modify_original_chunks(sample_data):

    query, embeddings, chunks = sample_data

    original_chunks = [
        chunk.copy()
        for chunk in chunks
    ]

    exact_search(query, embeddings, chunks, top_k=3)

    assert chunks == original_chunks


# --------------------------------------------------
# 4. Input validation: top_k
# --------------------------------------------------

@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_exact_search_rejects_non_positive_top_k(sample_data, top_k):

    query, embeddings, chunks = sample_data

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks, top_k)


@pytest.mark.parametrize("top_k", [1.5, "3", None, True])
def test_exact_search_rejects_invalid_top_k(sample_data, top_k):

    query, embeddings, chunks = sample_data

    with pytest.raises(TypeError):
        exact_search(query, embeddings, chunks, top_k)


# --------------------------------------------------
# 5. Input validation: chunks
# --------------------------------------------------

def test_exact_search_rejects_non_list_chunks(sample_data):

    query, embeddings, chunks = sample_data

    with pytest.raises(TypeError):
        exact_search(query, embeddings, tuple(chunks))


def test_exact_search_rejects_empty_chunks(sample_data):

    query, embeddings, _ = sample_data

    with pytest.raises(ValueError):
        exact_search(query, embeddings, [])


def test_exact_search_rejects_non_dictionary_chunks(sample_data):

    query, embeddings, _ = sample_data

    chunks = [
        {"chunk_id": 1},
        "invalid chunk",
        {"chunk_id": 3},
        {"chunk_id": 4}
    ]

    with pytest.raises(TypeError):
        exact_search(query, embeddings, chunks)


# --------------------------------------------------
# 6. Input validation: embedding types
# --------------------------------------------------

def test_exact_search_rejects_list_query_embedding(sample_data):

    _, embeddings, chunks = sample_data

    query = [[1.0, 0.0, 0.0]]

    with pytest.raises(TypeError):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_list_document_embeddings(sample_data):

    query, embeddings, chunks = sample_data

    with pytest.raises(TypeError):
        exact_search(query, embeddings.tolist(), chunks)


# --------------------------------------------------
# 7. Input validation: embedding shapes
# --------------------------------------------------

def test_exact_search_rejects_incorrect_query_shape(sample_data):

    _, embeddings, chunks = sample_data

    query = np.array([1.0, 0.0, 0.0])

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_multiple_query_embeddings(sample_data):

    _, embeddings, chunks = sample_data

    query = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_incorrect_document_embedding_dimensions(sample_data):

    query, _, chunks = sample_data

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.8],
        [0.0, 0.0]
    ])

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_mismatched_embedding_dimensions(sample_data):

    query, embeddings, chunks = sample_data

    query = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_mismatched_chunk_count(sample_data):

    query, embeddings, chunks = sample_data

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks[:-1])


def test_exact_search_rejects_empty_embeddings(sample_data):

    query, _, chunks = sample_data

    embeddings = np.empty((0, 3))

    with pytest.raises(ValueError):
        exact_search(query, embeddings, chunks)


# --------------------------------------------------
# 8. Input validation: normalization
# --------------------------------------------------

def test_exact_search_rejects_unnormalized_query(sample_data):

    _, embeddings, chunks = sample_data

    query = np.array([[2.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="query_embedding"):
        exact_search(query, embeddings, chunks)


def test_exact_search_rejects_unnormalized_document_embeddings(sample_data):

    query, embeddings, chunks = sample_data

    embeddings[1] = [0.0, 2.0, 0.0]

    with pytest.raises(ValueError, match="document embeddings"):
        exact_search(query, embeddings, chunks)


# --------------------------------------------------
# 9. Input validation: non-finite values
# --------------------------------------------------

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_exact_search_rejects_non_finite_query(sample_data, invalid_value):

    query, embeddings, chunks = sample_data

    query[0, 0] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        exact_search(query, embeddings, chunks)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_exact_search_rejects_non_finite_document_embeddings(sample_data, invalid_value):

    query, embeddings, chunks = sample_data

    embeddings[0, 0] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        exact_search(query, embeddings, chunks)
