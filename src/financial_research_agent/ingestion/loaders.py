"""Document loaders for PDF and plain-text files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass
class Document:
    """A single page or section from a source file."""

    content: str
    metadata: dict[str, object]


class PDFLoader:
    """Load pages from a PDF file using pdfplumber."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[Document]:
        """Return one Document per page that contains extractable text."""
        import pdfplumber  # local import keeps startup fast

        documents: list[Document] = []
        try:
            with pdfplumber.open(self.path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text: str = page.extract_text() or ""
                    if text.strip():
                        documents.append(
                            Document(
                                content=text,
                                metadata={
                                    "source": self.path.name,
                                    "page": page_num,
                                    "file_path": str(self.path),
                                },
                            )
                        )
        except Exception as exc:
            logger.error(f"Failed to load PDF {self.path}: {exc}")
        return documents


class TextLoader:
    """Load a plain-text file as a single Document."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[Document]:
        """Return one Document containing the full file contents."""
        try:
            text = self.path.read_text(encoding="utf-8")
            if not text.strip():
                return []
            return [
                Document(
                    content=text,
                    metadata={
                        "source": self.path.name,
                        "page": 1,
                        "file_path": str(self.path),
                    },
                )
            ]
        except Exception as exc:
            logger.error(f"Failed to load text file {self.path}: {exc}")
            return []


def load_file(path: Path) -> list[Document]:
    """Dispatch to the appropriate loader based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PDFLoader(path).load()
    if suffix in {".txt", ".md"}:
        return TextLoader(path).load()
    logger.warning(f"Unsupported file type: {path}")
    return []
