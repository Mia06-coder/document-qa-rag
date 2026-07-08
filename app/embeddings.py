"""
Embedding utilities for RAG pipelines.

Responsible for:
- Initializing embedding models.
- Converting documents into vector representations.

Author: Mia Mudzingwa
"""

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingGenerator:
    """
    Generates embeddings using Hugging Face models.
    """

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
    ):
        """
        Initialize embedding model.

        Args:
            model_name:
                Hugging Face embedding model identifier.
        """

        self.model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            },
        )

    def embed_documents(
        self,
        documents: list[Document],
    ) -> list[list[float]]:
        """
        Convert documents into embeddings.

        Args:
            documents:
                List of LangChain Document objects.

        Returns:
            List of vector embeddings.
        """

        if not documents:
            raise ValueError(
                "Documents list cannot be empty."
            )

        texts = [
            document.page_content
            for document in documents
        ]

        embeddings = self.model.embed_documents(texts)

        if not embeddings:
            raise RuntimeError(
                "Embedding generation failed."
            )

        return embeddings

    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Convert a user query into an embedding.

        Args:
            query:
                User question.

        Returns:
            Query embedding vector.
        """

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        return self.model.embed_query(query)
    
    @property
    def dimension(self):
        return len(self.embed_query("test"))