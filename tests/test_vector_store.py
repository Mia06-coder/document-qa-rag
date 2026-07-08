import pytest

from langchain_core.documents import Document

from app.vector_store import VectorStore


class FakeEmbeddings:
    """
    Deterministic embeddings for testing.
    """

    def embed_documents(self, texts):

        return [
            [0.1, 0.2, 0.3]
            for _ in texts
        ]


    def embed_query(self, text):

        return [
            0.1,
            0.2,
            0.3,
        ]


@pytest.fixture
def vector_store(tmp_path):

    return VectorStore(
        embedding_function=FakeEmbeddings(),
        persist_directory=str(
            tmp_path / "chroma"
        ),
        collection_name="test_collection",
    )


@pytest.fixture
def documents():

    return [
        Document(
            page_content="AI is transforming software.",
            metadata={
                "source": "ai.pdf",
            },
        ),
        Document(
            page_content="Machine learning uses data.",
            metadata={
                "source": "ml.pdf",
            },
        ),
    ]


def test_documents_are_added(
    vector_store,
    documents,
):

    result = vector_store.add_documents(
        documents
    )

    assert result == 2


def test_duplicate_ingestion_is_prevented(
    vector_store,
    documents,
):

    first = vector_store.add_documents(
        documents
    )

    second = vector_store.add_documents(
        documents
    )

    assert first == 2
    assert second == 0


def test_metadata_contains_identity(
    vector_store,
    documents,
):

    vector_store.add_documents(
        documents
    )

    stored = vector_store.store.get()

    metadata = stored["metadatas"][0]

    assert "document_id" in metadata
    assert "chunk_index" in metadata


def test_similarity_search_returns_documents(
    vector_store,
    documents,
):

    vector_store.add_documents(
        documents
    )

    results = vector_store.similarity_search(
        "AI technology",
        k=1,
    )

    assert len(results) == 1
    assert isinstance(
        results[0],
        Document,
    )


def test_empty_document_list_fails(
    vector_store,
):

    with pytest.raises(ValueError):

        vector_store.add_documents([])


def test_empty_query_fails(
    vector_store,
):

    with pytest.raises(ValueError):

        vector_store.similarity_search("")