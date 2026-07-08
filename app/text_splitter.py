"""
Text chunking utilities for RAG pipelines.

This module is responsible for:
- Splitting documents into smaller chunks.
- Preserving document metadata.
- Preparing documents for embedding.

Author: Mia Mudzingwa
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    """
    Splits documents into smaller chunks using
    RecursiveCharacterTextSplitter.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ):
        """
        Initialize text splitter.

        Args:
            chunk_size:
                Maximum number of characters per chunk.

            chunk_overlap:
                Number of overlapping characters between chunks.
        """

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\\n\\n",
                "\\n",
                " ",
                ""
            ],
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """
        Split documents into smaller chunks.

        Args:
            documents:
                List of LangChain Document objects.

        Returns:
            List of chunked Document objects.
        """

        if not documents:
            raise ValueError("Documents list cannot be empty.")

        chunks = self.splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No chunks were generated.")

        return chunks