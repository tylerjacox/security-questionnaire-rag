"""PDF document loading and text extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pdfplumber


@dataclass
class Document:
    """Represents an extracted document with metadata."""

    text: str
    source: str
    page_number: int
    total_pages: int

    @property
    def metadata(self) -> dict:
        """Return document metadata as a dictionary."""
        return {
            "source": self.source,
            "page_number": self.page_number,
            "total_pages": self.total_pages,
        }


class PDFLoader:
    """Load and extract text from PDF documents."""

    def __init__(self, docs_dir: Path | str):
        """Initialize the PDF loader.

        Args:
            docs_dir: Directory containing PDF files.
        """
        self.docs_dir = Path(docs_dir)

    def load_all(self) -> list[Document]:
        """Load all PDF files from the documents directory.

        Returns:
            List of Document objects with extracted text and metadata.
        """
        documents = []
        pdf_files = list(self.docs_dir.glob("**/*.pdf"))

        for pdf_path in pdf_files:
            docs = self.load_pdf(pdf_path)
            documents.extend(docs)

        return documents

    def load_pdf(self, pdf_path: Path | str) -> list[Document]:
        """Load a single PDF file.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of Document objects, one per page.
        """
        pdf_path = Path(pdf_path)
        documents = []

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)

            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""

                # Clean up the extracted text
                text = self._clean_text(text)

                if text.strip():
                    doc = Document(
                        text=text,
                        source=pdf_path.name,
                        page_number=page_num,
                        total_pages=total_pages,
                    )
                    documents.append(doc)

        return documents

    def _clean_text(self, text: str) -> str:
        """Clean extracted text.

        Args:
            text: Raw extracted text.

        Returns:
            Cleaned text.
        """
        # Replace multiple whitespace with single space
        import re

        text = re.sub(r"\s+", " ", text)

        # Remove leading/trailing whitespace
        text = text.strip()

        return text

    def get_pdf_count(self) -> int:
        """Get the number of PDF files in the directory.

        Returns:
            Number of PDF files found.
        """
        return len(list(self.docs_dir.glob("**/*.pdf")))
