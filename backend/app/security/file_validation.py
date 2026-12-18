"""Upload validation: extension allow-list, size cap, content sniffing, safe stored names."""
import hashlib
import uuid
from dataclasses import dataclass
from pathlib import PurePath

from app.core.errors import InvalidInput, PayloadTooLarge, UnsupportedFile

ALLOWED = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}


@dataclass(frozen=True)
class ValidatedUpload:
    display_name: str
    extension: str
    content_type: str
    checksum: str
    stored_name: str  # server-generated; never derived from user input


def sanitize_display_name(name: str) -> str:
    base = PurePath(name.replace("\\", "/")).name  # drop any directory components
    base = "".join(c for c in base if c.isprintable()).strip()
    return base[:200] or "upload"


def validate_upload(filename: str, content: bytes, max_bytes: int) -> ValidatedUpload:
    display = sanitize_display_name(filename or "")
    ext = PurePath(display).suffix.lower()
    if ext not in ALLOWED:
        raise UnsupportedFile(f"Unsupported file type '{ext or 'none'}'. Allowed: PDF, TXT, Markdown.")
    if len(content) == 0:
        raise InvalidInput("File is empty.")
    if len(content) > max_bytes:
        raise PayloadTooLarge(f"File exceeds the {max_bytes} byte limit.")
    if ext == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise UnsupportedFile("File content is not a valid PDF.")
    else:
        if b"\x00" in content:
            raise UnsupportedFile("File content is binary, not text.")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            raise UnsupportedFile("Text files must be UTF-8 encoded.") from None
    return ValidatedUpload(display, ext, ALLOWED[ext], hashlib.sha256(content).hexdigest(),
                           f"{uuid.uuid4().hex}{ext}")
