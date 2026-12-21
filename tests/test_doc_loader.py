import pytest  
import pymupdf
from App.document_loader import extract_text_by_page


def test_rejects_directory_named_pdf(tmp_path):

    fake_pdf = tmp_path / "x.pdf"
    fake_pdf.mkdir()

    with pytest.raises(
        ValueError,
        match="Path is not a file"
    ):
        extract_text_by_page(fake_pdf)

def test_rejects_password_protected_pdf(tmp_path):

    encrypted_pdf = tmp_path / "encrypted.pdf"

    # Create a PDF containing text
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Secret document")

    # Save it with password protection
    document.save(
        encrypted_pdf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123"
    )

    document.close()

    with pytest.raises(ValueError, match="password-protected"):
        extract_text_by_page(encrypted_pdf)


def test_preserves_empty_pages(tmp_path):

    pdf_path = tmp_path / "mixed.pdf"

    document = pymupdf.open()

    # Page 1: contains text
    page1 = document.new_page()
    page1.insert_text((72, 72), "Hello DocSense")

    # Page 2: completely blank
    document.new_page()

    # Page 3: contains text
    page3 = document.new_page()
    page3.insert_text((72, 72), "Backend engineering")

    document.save(pdf_path)
    document.close()

    pages = extract_text_by_page(pdf_path)

    assert len(pages) == 3

    assert pages[0]["has_text"] is True
    assert pages[1]["has_text"] is False
    assert pages[2]["has_text"] is True

    assert pages[1]["text"] == ""
    assert pages[1]["page_number"] == 2

def test_rejects_empty_pdf(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.touch()

    with pytest.raises(ValueError):
        extract_text_by_page(pdf_path)

def test_rejects_corrupted_pdf(tmp_path):
    pdf_path = tmp_path / "corrupted.pdf"

    pdf_path.write_bytes(b"This is not a PDF file")

    with pytest.raises(ValueError):
        extract_text_by_page(pdf_path)

def test_accepts_repaired_pdf(tmp_path):
    pdf_path = tmp_path / "truncated.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "DocSense test document")

    document.save(pdf_path)
    document.close()

    content = pdf_path.read_bytes()
    pdf_path.write_bytes(content[:-100])

    with pytest.warns(UserWarning, match="repaired"):
        pages = extract_text_by_page(pdf_path)

    assert len(pages) == 1