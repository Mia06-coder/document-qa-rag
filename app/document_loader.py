"""
Document loading utilities

This module is responsible for:
- Validating uploaded PDF files. 
- Extracting text from PDF documents.
- Returning LangChain Document objects.

Author: Mia Mudzingwa
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

class DocumentLoader:
    """
    Loads PDF documents using LangChain's PyPDFLoader.
    """

    SUPPORTED_EXTENSIONS = {".pdf"}

    @staticmethod
    def load_pdf(file_path: str|Path) -> list[Document]:
        """
            Load a PDF and return its pages as LangChain Documents.

            Args:
                file_path: Path to the PDF file.

            Returns:
                List[Document]:
                    One Document object per page.

            Raises:
                FileNotFoundError:
                    If the file does not exist.

                ValueError:
                    If the file is not a PDF.

                RuntimeError:
                    If the PDF cannot be read.
            """
        
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"The file {path} does not exist.")
        
        if path.suffix.lower() not in DocumentLoader.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. Only PDF files are supported."
                )
        
        try:
            loader = PyPDFLoader(str(path))
            documents = loader.load()
        
        except Exception as e:
            raise RuntimeError(
                f"Failed to load PDF {path.name}: {e}"
                "The file may be corrupted or unreadable."
            ) from e
        
        if not documents:
            raise ValueError(
                f"No text could be extracted from {path.name}."
                )

        return documents