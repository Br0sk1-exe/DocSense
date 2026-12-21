from App.document_loader import extract_text_by_page
from App.Chunker import chunk_pages

pdf_path = "data/sample.pdf"

try:
    pages = extract_text_by_page(pdf_path)

    chunks = chunk_pages(
        pages,
        max_words=200,
        overlap_words=30
    )

    for chunk in chunks:
        print(f"\n{'=' * 50}")
        print(f"CHUNK ID: {chunk['chunk_id']}")
        print(f"SECTION: {chunk['section']}")
        print(f"PAGES: {chunk['source_pages']}")
        print(f"WORD COUNT: {chunk['word_count']}")
        print("=" * 50)
        print(chunk["text"])

except (FileNotFoundError, ValueError) as error:
    print(f"Document processing failed: {error}")