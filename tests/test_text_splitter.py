import pytest

from langchain_core.documents import Document

from app.text_splitter import TextChunker


@pytest.fixture
def sample_documents():
    """
    Provides sample LangChain documents for testing.
    """
    return [
        Document(
            page_content=(
                "Artificial Intelligence is transforming the technology industry. "
                "Machine learning and generative AI are changing how software "
                "developers build applications. "
            ),
            metadata={
                "source": "sample.pdf",
                "page": 0,
            },
        )
    ]


def test_split_documents_returns_documents(sample_documents):
    """
    Splitting documents should return a list
    of LangChain Document objects.
    """
    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = chunker.split_documents(sample_documents)

    assert isinstance(chunks, list)
    assert len(chunks) > 0
    assert all(isinstance(chunk, Document) for chunk in chunks)


def test_split_documents_creates_multiple_chunks(sample_documents):
    """
    Large documents should be split into multiple chunks.
    """
    long_document = [
        Document(
            page_content="Artificial intelligence. " * 200,
            metadata={"source": "long.pdf"},
        )
    ]

    chunker = TextChunker(
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = chunker.split_documents(long_document)

    assert len(chunks) > 1


def test_chunk_preserves_metadata(sample_documents):
    """
    Metadata from the original document should be preserved
    for retrieval and source citations.
    """
    chunker = TextChunker()

    chunks = chunker.split_documents(sample_documents)

    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 0


def test_empty_documents_raise_error():
    """
    Empty document input should fail early.
    """
    chunker = TextChunker()

    with pytest.raises(ValueError):
        chunker.split_documents([])


def test_custom_chunk_size_is_applied(sample_documents):
    """
    Custom chunk sizes should affect generated chunks.
    """
    chunker = TextChunker(
        chunk_size=50,
        chunk_overlap=10,
    )

    chunks = chunker.split_documents(sample_documents)

    for chunk in chunks:
        assert len(chunk.page_content) <= 50