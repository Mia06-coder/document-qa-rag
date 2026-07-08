from pathlib import Path

from langchain_core.documents import Document

from app.ingestion_service import DocumentIngestionService


class MockDocumentLoader:
    """
    Fake loader.
    """

    def __init__(self):
        self.called_with = None


    def load_pdf(self, file_path):

        self.called_with = file_path

        return [
            Document(
                page_content="AI document content.",
                metadata={
                    "source": "sample.pdf"
                },
            )
        ]


class MockTextChunker:
    """
    Fake splitter.
    """

    def __init__(self):
        self.received_documents = None


    def split_documents(self, documents):

        self.received_documents = documents

        return [
            Document(
                page_content="AI chunk.",
                metadata={
                    "source": "sample.pdf"
                },
            )
        ]


class MockVectorStore:
    """
    Fake vector database.
    """

    def __init__(self):

        self.received_documents = None


    def add_documents(self, documents):

        self.received_documents = documents

        return len(documents)



def test_ingestion_pipeline_flow():

    loader = MockDocumentLoader()

    splitter = MockTextChunker()

    vector_store = MockVectorStore()


    service = DocumentIngestionService(
        document_loader=loader,
        text_chunker=splitter,
        vector_store=vector_store,
    )


    result = service.ingest(
        "data/sample.pdf"
    )


    assert result["filename"] == "sample.pdf"

    assert result["pages_processed"] == 1

    assert result["chunks_created"] == 1

    assert result["chunks_added"] == 1

    assert result["status"] == "completed"



def test_loader_receives_correct_file():

    loader = MockDocumentLoader()

    service = DocumentIngestionService(
        document_loader=loader,
        text_chunker=MockTextChunker(),
        vector_store=MockVectorStore(),
    )


    service.ingest(
        "documents/test.pdf"
    )


    assert loader.called_with == "documents/test.pdf"



def test_chunks_are_sent_to_vector_store():

    vector_store = MockVectorStore()


    service = DocumentIngestionService(
        document_loader=MockDocumentLoader(),
        text_chunker=MockTextChunker(),
        vector_store=vector_store,
    )


    service.ingest(
        "sample.pdf"
    )


    assert vector_store.received_documents is not None

    assert len(
        vector_store.received_documents
    ) == 1