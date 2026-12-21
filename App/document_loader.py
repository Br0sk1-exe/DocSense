
import warnings
import pymupdf
from pathlib import Path


def extract_text_by_page(pdf_path):

    pdf_path = Path(pdf_path)

    # Validate file path
    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []

    try:
        with pymupdf.open(pdf_path) as document:

            # Warn if PyMuPDF repaired the PDF
            if document.is_repaired:
                warnings.warn(
                    "This PDF was damaged. PyMuPDF repaired it "
                    "before processing.",
                    UserWarning
                )

            # Reject password-protected PDFs
            if document.needs_pass:
                raise ValueError(
                    "This PDF is password-protected. "
                    "Password-protected PDFs are not supported."
                )

            # Reject PDFs with zero pages
            if len(document) == 0:
                raise ValueError("The PDF contains no pages.")

            # Extract text page by page
            for page_number, page in enumerate(document, start=1):

                text = page.get_text()

                raw_blocks = page.get_text("blocks")

                blocks = []

                for block in raw_blocks:
                    x0, y0, x1, y1, block_text, *_ = block

                    if block_text.strip():
                        blocks.append({
                            "text": block_text,
                            "bbox": (x0, y0, x1, y1)
                    })

                page_data = {
                    "page_number": page_number,
                    "text": text,
                    "has_text": bool(text.strip()),
                    "blocks": blocks
                }

                extracted_pages.append(page_data)

    except pymupdf.FileDataError as error:
        raise ValueError(
            "The PDF is invalid or corrupted."
        ) from error

    # Reject PDFs without any extractable text
    if not any(page["text"].strip() for page in extracted_pages):
        raise ValueError(
            "No extractable text found. "
            "The PDF may be scanned or empty."
        )

    return extracted_pages
