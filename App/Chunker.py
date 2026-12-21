
import re
from collections import Counter
from math import ceil


MAX_HEADING_WORDS = 12

HEADING_PATTERN = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z].*)$"
)


# --------------------------------------------------
# BASIC HELPERS
# --------------------------------------------------

def normalize_text(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def count_words(text):
    return len(text.split())


def clean_paragraph(text):
    # Fix words split by hyphenation at line endings
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)

    # Replace remaining line breaks with spaces
    text = re.sub(r"\s*\n\s*", " ", text)

    return re.sub(r"[ \t]+", " ", text).strip()


def get_heading_level(text):
    text = text.strip()

    if not text or "\n" in text:
        return None

    if count_words(text) > MAX_HEADING_WORDS:
        return None

    if text[-1] in ".,;:":
        return None

    match = HEADING_PATTERN.match(text)

    if not match:
        return None

    return match.group(1).count(".") + 1


# --------------------------------------------------
# BLOCK EXTRACTION AND CLEANING
# --------------------------------------------------

def get_page_blocks(page):
    """
    Return text blocks in reading order.

    Requires blocks supplied by document_loader.py.
    """

    blocks = page.get("blocks", [])

    # Sort by vertical position, then horizontal position.
    # Suitable for ordinary single-column PDFs.
    return sorted(
        blocks,
        key=lambda block: (
            block["bbox"][1],
            block["bbox"][0]
        )
    )


def block_signature(text):
    """
    Normalize repeated page headers and page numbers.
    """

    text = " ".join(text.split())
    text = re.sub(r"\d+", "#", text)

    return text.lower()


def remove_repeated_blocks(pages, max_block_words=15):
    """
    Remove short blocks repeated across multiple pages.
    """

    text_pages = [
        page for page in pages
        if page["has_text"]
    ]

    if len(text_pages) < 3:
        return pages

    min_pages = max(
        3,
        ceil(0.5 * len(text_pages))
    )

    counts = Counter()
    blocks_by_page = {}

    for page in text_pages:

        blocks = get_page_blocks(page)

        blocks_by_page[page["page_number"]] = blocks

        signatures = {
            block_signature(block["text"])
            for block in blocks
            if count_words(block["text"]) <= max_block_words
        }

        counts.update(signatures)

    repeated = {
        signature
        for signature, count in counts.items()
        if count >= min_pages
    }

    cleaned_pages = []

    for page in pages:

        if not page["has_text"]:
            cleaned_pages.append(page)
            continue

        kept_blocks = []

        for block in blocks_by_page[page["page_number"]]:

            text = block["text"].strip()

            # Remove page-number patterns
            if re.fullmatch(
                r"Page\s+\d+\s+of\s+\d+",
                text,
                flags=re.IGNORECASE
            ):
                continue

            if block_signature(text) in repeated:
                continue

            kept_blocks.append(block)

        cleaned_pages.append({
            **page,
            "blocks": kept_blocks
        })

    return cleaned_pages


# --------------------------------------------------
# PARAGRAPH EXTRACTION
# --------------------------------------------------

def split_block(block_text):
    """
    Separate headings from body text inside a block.
    """

    lines = normalize_text(block_text).splitlines()

    paragraphs = []
    current_lines = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        # A standalone numbered heading starts a new unit.
        if get_heading_level(line) is not None:

            if current_lines:
                paragraphs.append({
                    "text": clean_paragraph(
                        "\n".join(current_lines)
                    ),
                    "heading_level": None
                })

                current_lines = []

            paragraphs.append({
                "text": line,
                "heading_level": get_heading_level(line)
            })

        else:
            current_lines.append(line)

    if current_lines:
        paragraphs.append({
            "text": clean_paragraph(
                "\n".join(current_lines)
            ),
            "heading_level": None
        })

    return [
        paragraph
        for paragraph in paragraphs
        if paragraph["text"]
    ]


def should_merge_paragraphs(previous, current, current_page):
    """
    Decide whether a paragraph continues across pages.
    """

    if current_page != previous["source_pages"][-1] + 1:
        return False

    if previous["heading_level"] is not None:
        return False

    previous_text = previous["text"].rstrip()

    if not previous_text:
        return False

    if previous_text[-1] in ".?!:":
        return False

    if current["heading_level"] is not None:
        return False

    return current["text"][0].islower()


def extract_paragraphs_with_pages(pages):
    """
    Convert page blocks into paragraphs with page metadata.
    """

    paragraphs = []

    for page in pages:

        if not page["has_text"]:
            continue

        page_number = page["page_number"]

        for block in get_page_blocks(page):

            units = split_block(block["text"])

            for unit in units:

                paragraph = {
                    "text": unit["text"],
                    "source_pages": [page_number],
                    "heading_level": unit["heading_level"]
                }

                if (
                    paragraphs
                    and should_merge_paragraphs(
                        paragraphs[-1],
                        paragraph,
                        page_number
                    )
                ):

                    paragraphs[-1]["text"] += (
                        " " + paragraph["text"]
                    )

                    paragraphs[-1]["source_pages"].append(
                        page_number
                    )

                else:
                    paragraphs.append(paragraph)

    return paragraphs


# --------------------------------------------------
# SECTION GROUPING
# --------------------------------------------------

def group_by_sections(paragraphs):
    """
    Group paragraphs under hierarchical headings.
    """

    sections = []

    heading_stack = []

    current = {
        "section": "General",
        "paragraphs": []
    }

    for paragraph in paragraphs:

        level = paragraph["heading_level"]

        if level is None:
            current["paragraphs"].append(paragraph)
            continue

        if current["paragraphs"]:
            sections.append(current)

        while (
            heading_stack
            and heading_stack[-1][0] >= level
        ):
            heading_stack.pop()

        heading_stack.append(
            (level, paragraph["text"])
        )

        current = {
            "section": " > ".join(
                title for _, title in heading_stack
            ),
            "paragraphs": []
        }

    if current["paragraphs"]:
        sections.append(current)

    return sections


# --------------------------------------------------
# PARAGRAPH SPLITTING
# --------------------------------------------------

def split_long_paragraph(paragraph, max_words):
    """
    Split oversized paragraphs at sentence boundaries.
    Hard-split oversized individual sentences if necessary.
    """

    text = paragraph["text"]

    if count_words(text) <= max_words:
        return [paragraph]

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    pieces = []
    current = ""

    for sentence in sentences:

        words = sentence.split()

        # Hard-split a sentence that exceeds the limit.
        sentence_parts = [
            " ".join(words[i:i + max_words])
            for i in range(0, len(words), max_words)
        ]

        for part in sentence_parts:

            candidate = f"{current} {part}".strip()

            if count_words(candidate) <= max_words:
                current = candidate

            else:
                if current:
                    pieces.append(current)

                current = part

    if current:
        pieces.append(current)

    return [
        {
            "text": piece,
            "source_pages": list(paragraph["source_pages"])
        }
        for piece in pieces
    ]


# --------------------------------------------------
# OVERLAP WITH PAGE PROVENANCE
# --------------------------------------------------

def get_overlap_with_pages(parts, overlap_words):
    """
    Get the last N words and the pages they originated from.
    """

    if overlap_words <= 0:
        return "", set()

    words_with_pages = []

    for part in parts:

        for word in part["text"].split():

            words_with_pages.append(
                (word, part["source_pages"])
            )

    tail = words_with_pages[-overlap_words:]

    overlap_text = " ".join(
        word for word, _ in tail
    )

    overlap_pages = set()

    for _, pages in tail:
        overlap_pages.update(pages)

    return overlap_text, overlap_pages


# --------------------------------------------------
# CHUNK CREATION
# --------------------------------------------------

def create_chunks(
    sections,
    max_words=200,
    overlap_words=30
):

    if (
        max_words <= 0
        or overlap_words < 0
        or overlap_words >= max_words
    ):
        raise ValueError(
            "Need max_words > 0 and "
            "0 <= overlap_words < max_words."
        )

    # Reserve room for overlap.
    piece_limit = max_words - overlap_words

    chunks = []

    def add_chunk(parts, section_name):

        text = "\n\n".join(
            part["text"] for part in parts
        )

        pages = set()

        for part in parts:
            pages.update(part["source_pages"])

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "text": text,
            "source_pages": sorted(pages),
            "section": section_name,
            "word_count": count_words(text)
        })

    for section in sections:

        current_parts = []

        for paragraph in section["paragraphs"]:

            pieces = split_long_paragraph(
                paragraph,
                piece_limit
            )

            for piece in pieces:

                current_text = "\n\n".join(
                    part["text"]
                    for part in current_parts
                )

                candidate = (
                    f"{current_text}\n\n{piece['text']}"
                    if current_text
                    else piece["text"]
                )

                if count_words(candidate) <= max_words:

                    current_parts.append(piece)

                else:

                    if current_parts:

                        add_chunk(
                            current_parts,
                            section["section"]
                        )

                    overlap_text, overlap_pages = (
                        get_overlap_with_pages(
                            current_parts,
                            overlap_words
                        )
                    )

                    current_parts = []

                    if overlap_text:

                        current_parts.append({
                            "text": overlap_text,
                            "source_pages": sorted(
                                overlap_pages
                            )
                        })

                    current_parts.append(piece)

        if current_parts:

            add_chunk(
                current_parts,
                section["section"]
            )

    return chunks


# --------------------------------------------------
# COMPLETE PIPELINE
# --------------------------------------------------

def chunk_pages(
    pages,
    max_words=200,
    overlap_words=30
):

    pages = remove_repeated_blocks(pages)

    paragraphs = extract_paragraphs_with_pages(
        pages
    )

    sections = group_by_sections(
        paragraphs
    )

    return create_chunks(
        sections,
        max_words,
        overlap_words
    )
