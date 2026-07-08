from langchain_core.documents import Document

from app.document_identity import DocumentIdentity


def test_same_content_generates_same_hash():
    content = "Artificial intelligence is changing software."

    hash_one = DocumentIdentity.generate_document_hash(content)
    hash_two = DocumentIdentity.generate_document_hash(content)

    assert hash_one == hash_two


def test_different_content_generates_different_hash():
    hash_one = DocumentIdentity.generate_document_hash(
        "Machine learning"
    )

    hash_two = DocumentIdentity.generate_document_hash(
        "Deep learning"
    )

    assert hash_one != hash_two


def test_sha256_hash_length():
    document_hash = DocumentIdentity.generate_document_hash(
        "test content"
    )

    assert len(document_hash) == 64


def test_chunk_ids_are_unique():

    document_hash = DocumentIdentity.generate_document_hash(
        "document"
    )

    chunk_one = DocumentIdentity.generate_chunk_id(
        document_hash,
        0,
    )

    chunk_two = DocumentIdentity.generate_chunk_id(
        document_hash,
        1,
    )

    assert chunk_one != chunk_two


def test_enrich_metadata_adds_identity():

    document = Document(
        page_content="AI is transforming technology."
    )

    result = DocumentIdentity.enrich_metadata(
        document,
        0,
    )

    assert "document_id" in result.metadata
    assert "chunk_index" in result.metadata
    assert result.metadata["chunk_index"] == 0