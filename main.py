
from App.document_loader import extract_text_by_page
from App.Chunker import chunk_pages
from App.embedder import (
    load_embedding_model,
    embed_chunks,
    generate_embeddings
)
from App.retriever import exact_search


def main():

    pdf_path = "Data/sample.pdf"

    # 1. Extract PDF content
    pages = extract_text_by_page(pdf_path)

    print(f"Extracted {len(pages)} pages.")

    # 2. Generate document chunks
    chunks = chunk_pages(
        pages,
        max_words=200,
        overlap_words=30
    )

    print(f"Generated {len(chunks)} chunks.")

    # 3. Load embedding model
    model = load_embedding_model()

    # 4. Generate document embeddings
    valid_chunks, embeddings = embed_chunks(chunks, model)

    print(f"Generated embeddings: {embeddings.shape}")

    # 5. Define test queries
    queries = [
        "How does supervised learning work?",
        "What is reinforcement learning?",
        "Explain linear regression."
    ]

    # 6. Perform exact retrieval for each query
    for query in queries:

        print("\n" + "=" * 65)
        print(f"QUERY: {query}")
        print("=" * 65)

        # Generate query embedding
        query_embedding = generate_embeddings(query, model)

        # Retrieve Top-3 chunks
        results = exact_search(
            query_embedding,
            embeddings,
            valid_chunks,
            top_k=3
        )

        # Display retrieved results
        for rank, result in enumerate(results, start=1):

            chunk = result["chunk"]
            score = result["score"]

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Section: {chunk['section']}")
            print(f"Pages: {chunk['source_pages']}")
            print(f"Similarity: {score:.4f}")
            print("-" * 50)
            print(chunk["text"])


if __name__ == "__main__":

    try:
        main()

    except (FileNotFoundError, ValueError, TypeError) as error:
        print(f"Processing failed: {error}")
