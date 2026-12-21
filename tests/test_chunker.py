
from App.Chunker import (
    extract_paragraphs_with_pages,
    split_long_paragraph,
    get_overlap_with_pages,
    create_chunks,
)


# Helper: create page data matching the updated PDF loader
def make_page(page_number, text=""):
    blocks = []

    if text.strip():
        blocks.append({
            "text": text,
            "bbox": (50, 50, 500, 100)
        })

    return {
        "page_number": page_number,
        "text": text,
        "has_text": bool(text.strip()),
        "blocks": blocks
    }


# 1. Merge incomplete paragraphs across consecutive pages
def test_merge_paragraph_across_pages():
    pages = [
        make_page(1, "Neural networks consist of interconnected"),
        make_page(2, "neurons that process information.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 1
    assert "interconnected neurons" in result[0]["text"]
    assert result[0]["source_pages"] == [1, 2]


# 2. Don't merge complete sentences
def test_dont_merge_complete_sentences():
    pages = [
        make_page(1, "Neural networks process information."),
        make_page(2, "They are used in AI.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 3. Don't merge across a blank page
def test_dont_merge_across_blank_page():
    pages = [
        make_page(1, "Neural networks consist of interconnected"),
        make_page(2),
        make_page(3, "neurons that process information.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 4. Don't merge a paragraph with a heading
def test_dont_merge_heading():
    pages = [
        make_page(1, "Neural networks are powerful models"),
        make_page(2, "2. Deep Learning")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 5. Don't merge content after a heading with that heading
def test_dont_merge_after_heading():
    pages = [
        make_page(1, "1. Introduction"),
        make_page(2, "This chapter introduces neural networks.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 6. Short paragraphs should remain intact
def test_short_paragraph_not_split():
    paragraph = {
        "text": "Neural networks learn patterns from data.",
        "source_pages": [1]
    }

    result = split_long_paragraph(paragraph, max_words=200)

    assert len(result) == 1
    assert result[0]["text"] == paragraph["text"]


# 7. Long paragraphs should be split
def test_long_paragraph_split():
    sentence = "Neural networks learn patterns from data. "

    paragraph = {
        "text": sentence * 50,
        "source_pages": [1, 2]
    }

    result = split_long_paragraph(paragraph, max_words=100)

    assert len(result) > 1

    for piece in result:
        assert len(piece["text"].split()) <= 100


# 8. Overlap should preserve text and page provenance
def test_get_overlap():
    parts = [
        {
            "text": " ".join(f"word{i}" for i in range(20)),
            "source_pages": [1]
        },
        {
            "text": " ".join(f"next{i}" for i in range(20)),
            "source_pages": [2]
        }
    ]

    overlap_text, overlap_pages = get_overlap_with_pages(parts, 30)

    expected = (
        " ".join(f"word{i}" for i in range(10, 20))
        + " "
        + " ".join(f"next{i}" for i in range(20))
    )

    assert overlap_text == expected
    assert overlap_pages == {1, 2}


# 9. Chunks should not cross section boundaries
def test_chunks_do_not_cross_sections():
    sections = [
        {
            "section": "Introduction",
            "paragraphs": [
                {
                    "text": "Introduction content.",
                    "source_pages": [1]
                }
            ]
        },
        {
            "section": "Conclusion",
            "paragraphs": [
                {
                    "text": "Conclusion content.",
                    "source_pages": [2]
                }
            ]
        }
    ]

    chunks = create_chunks(sections)

    assert len(chunks) == 2
    assert chunks[0]["section"] == "Introduction"
    assert chunks[1]["section"] == "Conclusion"


# 10. Consecutive chunks should share the configured overlap
def test_chunk_overlap():
    sections = [{
        "section": "Introduction",
        "paragraphs": [
            {
                "text": " ".join(f"word{i}" for i in range(150)),
                "source_pages": [1]
            },
            {
                "text": " ".join(f"next{i}" for i in range(150)),
                "source_pages": [2]
            }
        ]
    }]

    chunks = create_chunks(sections)

    assert len(chunks) == 2

    assert (
        chunks[1]["text"].split()[:30]
        == chunks[0]["text"].split()[-30:]
    )

    assert chunks[0]["source_pages"] == [1]
    assert chunks[1]["source_pages"] == [1, 2]
