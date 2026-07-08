from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.document_loader import DocumentLoader


TEST_PDF = Path("data/documents/IEEE_Comp_Internship.pdf")


def test_load_pdf_returns_documents():
    """
    Loading a valid PDF should return a non-empty list
    of LangChain Document objects.
    """
    documents = DocumentLoader.load_pdf(TEST_PDF)

    assert isinstance(documents, list)
    assert len(documents) > 0
    assert all(isinstance(doc, Document) for doc in documents)


def test_document_contains_text():
    """
    Every returned document should contain extracted text.
    """
    documents = DocumentLoader.load_pdf(TEST_PDF)

    assert documents[0].page_content.strip() != ""


def test_document_contains_metadata():
    """
    PyPDFLoader should include metadata for each page.
    """
    documents = DocumentLoader.load_pdf(TEST_PDF)

    metadata = documents[0].metadata

    assert "source" in metadata
    assert "page" in metadata


def test_missing_pdf_raises_file_not_found():
    """
    Loading a missing file should raise FileNotFoundError.
    """
    with pytest.raises(FileNotFoundError):
        DocumentLoader.load_pdf("does_not_exist.pdf")


def test_invalid_file_extension_raises_value_error(tmp_path):
    """
    Only PDF files should be accepted.
    """
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Hello World")

    with pytest.raises(ValueError):
        DocumentLoader.load_pdf(txt_file)

def test_corrupted_pdf_raises_runtime_error(tmp_path):
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_text("This is not a real PDF.")

    with pytest.raises(RuntimeError):
        DocumentLoader.load_pdf(bad_pdf)