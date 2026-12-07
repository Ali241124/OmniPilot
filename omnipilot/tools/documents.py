"""Local document search & text extraction.

The agent can find a document the way a person would: by file name or by
words inside it. Search covers the user's home folder (Documents,
Desktop, Downloads, OneDrive, ...) and the project, and skips build/cache
directories so a query stays fast.

Text extraction is dependency-light:
- plain text / code / csv / json  → read as UTF-8
- .docx / .pptx                   → read the Office XML directly (zipfile)
- .xlsx / .xlsm                   → openpyxl (already a dependency)
- .pdf                            → pypdf when installed, otherwise skipped
  with a clear note (never a crash)

Reads are confined to the user's home directory and the project root, so
the LLM cannot wander into system folders.
"""
from __future__ import annotations

import html
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".ini", ".cfg", ".toml", ".log", ".xml", ".html",
    ".htm", ".py", ".js", ".ts", ".tsx", ".jsx", ".css", ".sql", ".sh",
    ".ps1", ".bat", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".rb",
}
DOC_EXTS = {".docx", ".pptx", ".xlsx", ".xlsm", ".pdf"}
SEARCHABLE_EXTS = TEXT_EXTS | DOC_EXTS

# Directories never worth walking for a personal document search.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "site-packages", "$recycle.bin", "system volume information",
    "windows", "program files", "program files (x86)", "programdata",
    "appdata", ".cache", ".npm", ".ollama", "ms-playwright",
    "onedrivetemp", ".vscode", ".idea", "build", "dist",
}

MAX_FILE_BYTES = 2_000_000      # don't read giant files
MAX_TEXT_CHARS = 40_000         # cap text used for matching

# Words that describe the request, not the document being looked for.
STOPWORDS = {
    "the", "a", "an", "my", "your", "for", "and", "then", "in", "of",
    "to", "on", "with", "please", "search", "find", "look", "locate",
    "list", "show", "tell", "me", "them", "all", "that", "which",
    "file", "files", "document", "documents", "folder", "folders",
    "project", "disk", "about", "mention", "mentioning", "containing",
    "words", "name", "named", "result", "results", "matching", "open",
    "read", "summarise", "summarize", "summarizing", "summarising",
    "report", "reporting", "collect", "review", "navigate", "inside",
    "from", "is", "are", "was", "were", "be", "can", "you",
}


# ---------------------------------------------------------------- paths

def home_roots() -> list[Path]:
    """Places a person keeps documents."""
    home = Path.home()
    out = [home / name for name in ("Documents", "Desktop", "Downloads")]
    for base in (home, home / "OneDrive"):
        out.append(base / "Documents")
        out.append(base / "Desktop")
    out.append(home)
    seen: list[Path] = []
    for p in out:
        if p.is_dir() and p.resolve() not in seen:
            seen.append(p.resolve())
    return seen


def allowed_roots() -> list[Path]:
    roots = [PROJECT_ROOT.resolve(), Path.home().resolve()]
    return roots


def _within_allowed(p: Path) -> bool:
    p = p.resolve()
    return any(p == r or r in p.parents for r in allowed_roots())


def resolve_path(raw: str | os.PathLike) -> Path:
    """Resolve a path for reading; must stay inside home or the project."""
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    if not _within_allowed(p):
        raise ValueError(f"path {raw!r} is outside your home folder and the project")
    return p


def search_roots_for(root: Optional[str]) -> Optional[list[Path]]:
    """Turn an optional user/LLM-supplied root into search directories.

    Accepts absolute paths and names like "Documents" / "Downloads".
    A schema placeholder ("optional folder like Documents") means
    "use the defaults" rather than an error.
    """
    if not root:
        return None
    low = str(root).strip().lower()
    if "optional" in low or low in {"folder", "the folder", "example", "..."}:
        return None
    if "project" in low and ("folder" in low or "root" in low):
        return [PROJECT_ROOT]
    p = Path(root).expanduser()
    candidates = [p] if p.is_absolute() else [PROJECT_ROOT / p, Path.home() / p]
    for c in candidates:
        if c.is_dir() and _within_allowed(c):
            return [c.resolve()]
    raise ValueError(f"search folder not found or not allowed: {root!r}")


# ------------------------------------------------------------ extraction

def _clean_xml_text(xml: str) -> str:
    # Paragraph / slide / row boundaries become newlines, everything else
    # (tags) is dropped, then entities are decoded.
    xml = re.sub(r"</(?:w:p|a:p|text:p|row|w:tr|a:tr)>", "\n", xml)
    xml = re.sub(r"<(?:w:tab|a:tab)/>", "\t", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    return html.unescape(xml)


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if re.fullmatch(r"word/document\d*\.xml", n)]
        return "\n".join(_clean_xml_text(z.read(n).decode("utf-8", "replace"))
                         for n in sorted(names))


def _pptx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist()
                       if re.fullmatch(r"ppt/slides/slide\d+\.xml", n))
        return "\n".join(_clean_xml_text(z.read(n).decode("utf-8", "replace"))
                         for n in names)


def _xlsx_text(path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError:
        return ""
    wb = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    try:
        for ws in wb.worksheets:
            parts.append(f"## {ws.title}")
            for row in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v) for v in row]
                if any(cells):
                    parts.append("\t".join(cells))
    finally:
        wb.close()
    return "\n".join(parts)


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader  # optional
    except ImportError:
        return ""
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def extract_text(path: str | os.PathLike, max_chars: int = 8_000) -> str:
    """Readable text of a document, whatever its format. Never raises on an
    unknown format — returns an empty string instead."""
    p = Path(path)
    suffix = p.suffix.lower()
    try:
        if suffix in TEXT_EXTS:
            raw = p.read_text(encoding="utf-8", errors="replace")
        elif suffix == ".docx":
            raw = _docx_text(p)
        elif suffix == ".pptx":
            raw = _pptx_text(p)
        elif suffix in (".xlsx", ".xlsm"):
            raw = _xlsx_text(p)
        elif suffix == ".pdf":
            raw = _pdf_text(p)
        else:
            raw = p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    return raw[:max_chars]


def list_dir(path: str | os.PathLike = ".", limit: int = 100) -> list[dict]:
    """Shallow listing used by the file surface (name/size/modified)."""
    p = resolve_path(path)
    if not p.is_dir():
        raise ValueError(f"not a directory: {p}")
    out: list[dict] = []
    for entry in sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name.lower())):
        try:
            stat = entry.stat()
        except OSError:
            continue
        out.append({"name": entry.name, "path": str(entry),
                    "is_dir": entry.is_dir(), "size": stat.st_size,
                    "modified": stat.st_mtime})
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- search

@dataclass
class DocHit:
    path: str
    name: str
    score: int
    snippet: str
    size: int
    matched: str          # "name" | "content"

    def to_dict(self) -> dict:
        return {"path": self.path, "name": self.name, "score": self.score,
                "snippet": self.snippet, "size": self.size,
                "matched": self.matched}


def _tokens(query: str) -> list[str]:
    raw = [t.lower() for t in re.findall(r"[\w']+", query) if len(t) > 1]
    meaningful = [t for t in raw if t not in STOPWORDS]
    # A query made only of generic words is still better than no search.
    return meaningful or raw


def _snippet(text: str, tokens: list[str], width: int = 180) -> str:
    low = text.lower()
    pos = -1
    for t in tokens:
        pos = low.find(t)
        if pos >= 0:
            break
    if pos < 0:
        return re.sub(r"\s+", " ", text[:width]).strip()
    start = max(0, pos - width // 3)
    chunk = text[start:start + width]
    return re.sub(r"\s+", " ", chunk).strip()


def _name_score(name: str, query: str, tokens: list[str]) -> int:
    low = name.lower()
    q = query.lower().strip()
    if not q:
        return 0
    if low == q or low == q + Path(name).suffix.lower():
        return 100
    score = 0
    if q in low:
        score += 60
    hits = sum(1 for t in tokens if t in low)
    score += hits * 15
    if tokens and hits == len(tokens):
        score += 20
    return score


def search_documents(query: str, roots: Optional[Iterable[str | Path]] = None,
                     name_only: bool = False, limit: int = 10,
                     max_files: int = 6_000) -> list[DocHit]:
    """Find documents by file name and/or text content.

    `roots` defaults to the user's usual document folders; an explicit
    root list is used as-is (the CLI/agent passes only checked folders).
    """
    tokens = _tokens(query)
    if not query.strip() or not tokens:
        return []
    if roots is None:
        dirs = home_roots()
    else:
        dirs = [Path(r).expanduser() for r in roots]

    hits: list[DocHit] = []
    scanned = 0
    for root in dirs:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.startswith("~$"):
                    continue
                scanned += 1
                if scanned > max_files:
                    break
                p = Path(dirpath) / fn
                score = _name_score(fn, query, tokens)
                matched = "name" if score > 0 else ""
                snippet = ""
                if not name_only and p.suffix.lower() in SEARCHABLE_EXTS:
                    try:
                        size = p.stat().st_size
                    except OSError:
                        size = 0
                    if 0 < size <= MAX_FILE_BYTES:
                        text = extract_text(p, MAX_TEXT_CHARS)
                        if text:
                            low = text.lower()
                            body_hits = sum(low.count(t) for t in tokens)
                            if body_hits:
                                score += min(body_hits * 5, 40)
                                matched = "content" if not matched else "name+content"
                                snippet = _snippet(text, tokens)
                if score > 0:
                    try:
                        size = p.stat().st_size
                    except OSError:
                        size = 0
                    hits.append(DocHit(path=str(p), name=fn, score=score,
                                       snippet=snippet, size=size,
                                       matched=matched or "name"))
            if scanned > max_files:
                break
        if scanned > max_files:
            break

    hits.sort(key=lambda h: (-h.score, h.name.lower()))
    return hits[:limit]


def format_hits(hits: list[DocHit]) -> str:
    if not hits:
        return "No matching documents found."
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"{i}. {h.name}  ({h.matched}, score {h.score})")
        lines.append(f"   {h.path}")
        if h.snippet:
            lines.append(f"   … {h.snippet}")
    return "\n".join(lines)
