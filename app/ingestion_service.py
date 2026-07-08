"""
Document ingestion service.

Responsible for orchestrating:
- Document loading
- Text chunking
- Embedding generation
- Vector storage

Author: Mia Mudzingwa
"""

from pathlib import Path

from app.interfaces import (
    DocumentLoaderProtocol,
    TextChunkerProtocol,
    VectorStoreProtocol,
)


class DocumentIngestionService:
    """
    Coordinates the document ingestion pipeline.
    """

    def __init__(
        self,
        document_loader: DocumentLoaderProtocol,
        text_chunker: TextChunkerProtocol,
        vector_store: VectorStoreProtocol,
    ):
        """
        Initialize ingestion service.

        Dependencies are injected instead of created internally.
        """

        self.document_loader = document_loader
        self.text_chunker = text_chunker
        self.vector_store = vector_store


    def ingest(
        self,
        file_path: str | Path,
    ) -> dict:
        """
        Process a document through the RAG ingestion pipeline.

        Args:
            file_path:
                Path to uploaded document.

        Returns:
            Ingestion summary.
        """

        # 1. Load document
        documents = (
            self.document_loader.load_pdf(
                file_path
            )
        )


        # 2. Split into chunks
        chunks = (
            self.text_chunker.split_documents(
                documents
            )
        )


        # 3. Store embeddings + chunks
        added_chunks = (
            self.vector_store.add_documents(
                chunks
            )
        )


        return {
            "filename": Path(file_path).name,
            "pages_processed": len(documents),
            "chunks_created": len(chunks),
            "chunks_added": added_chunks,
            "status": "completed",
        }