from io import BytesIO

import pytest
from docx import Document
from pypdf import PdfWriter

from app.extract import ExtractionError, UnsupportedFileType, extract_text


def make_docx(*paragraphs: str) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_txt_utf8_and_bom():
    assert extract_text("a.txt", "café".encode()) == "café"
    assert extract_text("a.txt", "\ufeffhello".encode()) == "hello"


def test_txt_not_utf8_is_a_clear_error():
    with pytest.raises(ExtractionError, match="UTF-8"):
        extract_text("a.txt", "café".encode("latin-1"))


def test_docx_paragraphs():
    assert extract_text("notes.docx", make_docx("First.", "Second.")) == "First.\nSecond."


def test_corrupt_docx_is_a_clear_error():
    with pytest.raises(ExtractionError, match="DOCX"):
        extract_text("broken.docx", b"not a zip file")


def test_legacy_doc_is_rejected_with_advice():
    with pytest.raises(UnsupportedFileType, match="docx"):
        extract_text("old.doc", b"\xd0\xcf\x11\xe0")


def test_extension_check_is_case_insensitive():
    assert extract_text("README.TXT", b"hi") == "hi"


def test_unknown_extension():
    with pytest.raises(UnsupportedFileType):
        extract_text("image.png", b"\x89PNG")


def test_blank_pdf_has_no_text_but_reads():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = BytesIO()
    writer.write(buf)
    assert extract_text("blank.pdf", buf.getvalue()).strip() == ""


def test_corrupt_pdf_is_a_clear_error():
    with pytest.raises(ExtractionError, match="PDF"):
        extract_text("broken.pdf", b"%PDF-1.4 garbage")
