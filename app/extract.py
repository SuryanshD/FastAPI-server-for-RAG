"""Turn an uploaded file into plain text."""

import zipfile
from io import BytesIO
from pathlib import PurePath

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")


class UnsupportedFileType(ValueError):
    """The file extension isn't one we can read."""


class ExtractionError(ValueError):
    """The file has a supported extension but couldn't be read."""


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a PDF, DOCX or TXT file.

    Raises UnsupportedFileType or ExtractionError with a message that is safe
    to show to the client.
    """
    suffix = PurePath(filename).suffix.lower()

    if suffix == ".doc":
        # Legacy binary Word. python-docx only reads the .docx (zip) format.
        raise UnsupportedFileType(
            "Legacy .doc files aren't supported. Save the file as .docx and try again."
        )
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(
            f"Unsupported file type '{suffix or filename}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    if suffix == ".pdf":
        return _pdf_text(data)
    if suffix == ".docx":
        return _docx_text(data)
    return _txt_text(data)


def _pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except (PyPdfError, ValueError, OSError) as exc:
        raise ExtractionError(f"Couldn't read PDF: {exc}") from exc
    return "\n".join(pages)


def _docx_text(data: bytes) -> str:
    try:
        document = Document(BytesIO(data))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise ExtractionError("Couldn't read DOCX: the file is not a valid Word document.") from exc
    return "\n".join(p.text for p in document.paragraphs)


def _txt_text(data: bytes) -> str:
    # utf-8-sig also strips a byte-order mark if one is present.
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("Text files must be UTF-8 encoded.") from exc
