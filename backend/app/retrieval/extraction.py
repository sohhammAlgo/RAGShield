"""Text extraction for PDF / TXT / Markdown. Returns (page_number | None, text) pairs."""
from pathlib import Path

from pypdf import PdfReader

from app.core.errors import InvalidInput


def extract_pages(path: Path, extension: str, max_pages: int = 500, max_chars: int = 2_000_000) -> list[tuple[int | None, str]]:
    if extension == ".pdf":
        try:
            reader = PdfReader(str(path))
            if len(reader.pages) > max_pages:
                raise InvalidInput(f"The PDF has {len(reader.pages)} pages; the limit is {max_pages}.")
            pages, total = [], 0
            for i, p in enumerate(reader.pages):
                text = p.extract_text() or ""
                total += len(text)
                if total > max_chars:  # stop early: protects against decompression/text bombs
                    raise InvalidInput(f"The document contains more than {max_chars} characters of text.")
                pages.append((i + 1, text))
        except InvalidInput:
            raise
        except Exception:
            raise InvalidInput("The PDF could not be parsed (corrupt or encrypted).") from None
    else:
        text = path.read_text(encoding="utf-8")
        if len(text) > max_chars:
            raise InvalidInput(f"The document contains more than {max_chars} characters of text.")
        pages = [(None, text)]
    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise InvalidInput("No extractable text found in the document.")
    return pages
