"""
Document identity utilities.

Responsible for:
- Generating stable document hashes.
- Creating unique chunk IDs.

Author: Mia Mudzingwa
"""

import hashlib

from langchain_core.documents import Document


class DocumentIdentity:
    """
    Generates deterministic IDs for documents.
    """

    @staticmethod
    def generate_document_hash(
        content: str,
    ) -> str:
        """
        Generate SHA256 hash for content.
        """

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()


    @staticmethod
    def generate_chunk_id(
        document_hash: str,
        chunk_index: int,
    ) -> str:
        """
        Generate unique chunk identifier.
        """

        return (
            f"{document_hash}_chunk_{chunk_index}"
        )


    @staticmethod
    def enrich_metadata(
        document: Document,
        chunk_index: int,
    ) -> Document:
        """
        Add identity metadata to document.
        """

        document_hash = (
            DocumentIdentity.generate_document_hash(
                document.page_content
            )
        )

        document.metadata.update(
            {
                "document_id": document_hash,
                "chunk_index": chunk_index,
            }
        )

        return document