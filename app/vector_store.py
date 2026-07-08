"""
Vector database utilities for RAG pipelines.

Responsible for:
- Creating and managing Chroma vector stores.
- Storing document embeddings.
- Performing similarity searches.

Author: Mia Mudzingwa
"""

from pathlib import Path

from app.document_identity import DocumentIdentity

from langchain_core.documents import Document
from langchain_chroma import Chroma


class VectorStore:
    """
    Wrapper around Chroma vector database.
    """

    def __init__(
        self,
        embedding_function,
        persist_directory: str = "vectorstore",
        collection_name: str = "documents",
    ):
        """
        Initialize vector store.

        Args:
            embedding_function:
                Embedding model used to create vectors.

            persist_directory:
                Location where Chroma database is stored.

            collection_name:
                Name of Chroma collection.
        """

        self.persist_directory = Path(persist_directory)

        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_function,
            persist_directory=str(self.persist_directory),
        )

    def add_documents(
        self,
        documents: list[Document],
    ) -> int:
        """
        Add documents to vector database while preventing duplicates.

        Args:
            documents:
                Chunked LangChain documents.

        Returns:
            Number of new documents added.
        """

        if not documents:
            raise ValueError(
                "Documents list cannot be empty."
            )

        enriched_documents = []
        ids = []

        for index, document in enumerate(documents):
            document = (
                DocumentIdentity.enrich_metadata(
                document,
                index,
                )
            )

            document_id = (
                DocumentIdentity.generate_chunk_id(
                    document.metadata["document_id"],
                    index,
                )
            )

            ids.append(document_id)

            enriched_documents.append(
                document
            )


        existing_ids = set(
            self.store.get()["ids"]
        )


        new_documents = []
        new_ids = []


        for doc, doc_id in zip(
            enriched_documents,
            ids,
        ):

            if doc_id not in existing_ids:
                new_documents.append(doc)
                new_ids.append(doc_id)


        if not new_documents:
            return 0


        self.store.add_documents(
            documents=new_documents,
            ids=new_ids,
        )


        return len(new_documents)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
    ) -> list[Document]:
        """
        Retrieve documents similar to a query.

        Args:
            query:
                User question.

            k:
                Number of documents to return.

        Returns:
            Relevant documents.
        """

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        return self.store.similarity_search(
            query,
            k=k,
        )