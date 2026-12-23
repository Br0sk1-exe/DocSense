
import numpy as np

from App.document_loader import extract_text_by_page
from App.Chunker import chunk_pages
from App.embedder import (
    load_embedding_model,
    embed_chunks,
    generate_embeddings
)


def main():

    pdf_path = "Data/sample.pdf"

    # Step 1: Extract PDF content
    pages = extract_text_by_page(pdf_path)

    print(f"Extracted {len(pages)} pages.")

    # Step 2: Generate chunks
    chunks = chunk_pages(
        pages,
        max_words=200,
        overlap_words=30
    )

    print(f"Generated {len(chunks)} chunks.")

    # Step 3: Load embedding model
    model = load_embedding_model()

    # Step 4: Generate chunk embeddings
    valid_chunks, embeddings = embed_chunks(chunks, model)

    print("\nAvailable chunks:")

    for chunk in valid_chunks:
        print(
            f"Chunk {chunk['chunk_id']}: "
            f"{chunk['section']} | "
            f"{chunk['word_count']} words"
        )

    # Step 5: Generate query embedding
    query = "How does supervised learning work?"

    query_embedding = generate_embeddings(query, model)

    print("\nQuery embedding shape:", query_embedding.shape)

    # Step 6: Calculate cosine similarity
    similarity_scores = np.dot(
        embeddings,
        query_embedding.T
    )

    print("\nSimilarity scores:")

    for chunk, score in zip(valid_chunks, similarity_scores):
        print(
            f"Chunk {chunk['chunk_id']}: "
            f"{score[0]:.4f} | "
            f"{chunk['section']}"
        )

    # Step 7: Verify embedding pipeline
    print("\nEmbedding Pipeline Results")
    print("--------------------------")

    print("Valid chunks:", len(valid_chunks))
    print("Embedding matrix shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])

    print(
        "First embedding norm:",
        np.linalg.norm(embeddings[0])
    )


if __name__ == "__main__":
    try:
        main()

    except (FileNotFoundError, ValueError) as error:
        print(f"Processing failed: {error}")
