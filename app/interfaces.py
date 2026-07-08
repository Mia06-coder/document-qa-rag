"""
Interfaces used for dependency injection.

Using Protocol allows:
- Real implementations
- Test mocks
- Future replacements

to share the same contract.
"""

from pathlib import Path

from typing import Protocol

from langchain_core.documents import Document


class DocumentLoaderProtocol(Protocol):
    """
    Contract for document loaders.
    """

    def load_pdf(
        self,
        file_path: str|Path,
    ) -> list[Document]:
        ...


class TextChunkerProtocol(Protocol):
    """
    Contract for text splitters.
    """

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        ...


class VectorStoreProtocol(Protocol):
    """
    Contract for vector stores.
    """

    def add_documents(
        self,
        documents: list[Document],
    ) -> int:
        ...