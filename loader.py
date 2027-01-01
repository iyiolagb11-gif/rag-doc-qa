"""Load plain-text and Markdown documents from the docs/ folder.

To use your own documents later: put your .txt/.md files in docs/
(replacing or alongside the samples) and restart the app. No code
changes are needed.
"""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class LoadedDocument:
    source: str  # filename only
    path: Path
    text: str


def load_documents(docs_dir):
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(
            f"Documents folder not found: {docs_dir}\n"
            "Create it and add .txt or .md files (sample files are in docs/)."
        )

    files = sorted(
        p for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise ValueError(
            f"No .txt or .md files found in {docs_dir}. "
            "Add a document there and restart."
        )

    return [
        LoadedDocument(p.name, p, p.read_text(encoding="utf-8"))
        for p in files
    ]
