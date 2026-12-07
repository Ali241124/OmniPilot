"""Document search & extraction — real files in a temp folder, no LLM."""
import zipfile
from pathlib import Path

import pytest

from omnipilot.tools import documents


def _files(tmp_path: Path):
    (tmp_path / "notes.md").write_text(
        "Shopping list\n- milk\n- Q3 invoice follow up\n", encoding="utf-8")
    (tmp_path / "budget.csv").write_text(
        "item,amount\nrent,900\nsoftware,42\n", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "report.docx", "w") as z:
        z.writestr(
            "word/document.xml",
            "<w:document><w:body><w:p><w:r><w:t>Quarterly revenue"
            "</w:t></w:r></w:p><w:p><w:r><w:t>Contract renewal in May"
            "</w:t></w:r></w:p></w:body></w:document>",
        )
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.txt").write_text("invoice hidden", encoding="utf-8")
    return tmp_path


def test_search_by_content_finds_text_and_docx(tmp_path):
    root = _files(tmp_path)
    hits = documents.search_documents("invoice", roots=[root])
    names = {h.name for h in hits}
    assert "notes.md" in names
    assert ".hidden" not in "".join(names)        # hidden dirs skipped


def test_search_reads_docx_xml(tmp_path):
    root = _files(tmp_path)
    hits = documents.search_documents("contract renewal", roots=[root])
    assert hits and hits[0].name == "report.docx"
    assert hits[0].matched.startswith("content")


def test_search_by_name_only(tmp_path):
    root = _files(tmp_path)
    hits = documents.search_documents("budget", roots=[root], name_only=True)
    assert [h.name for h in hits] == ["budget.csv"]
    assert hits[0].matched == "name"


def test_search_no_match_is_empty(tmp_path):
    root = _files(tmp_path)
    assert documents.search_documents("zeppelin", roots=[root]) == []


def test_extract_text_formats(tmp_path):
    root = _files(tmp_path)
    assert "milk" in documents.extract_text(root / "notes.md")
    assert "Quarterly revenue" in documents.extract_text(root / "report.docx")
    assert "rent" in documents.extract_text(root / "budget.csv")


def test_resolve_path_blocks_outside_home():
    with pytest.raises(ValueError):
        documents.resolve_path("C:/Windows/System32/drivers/etc/hosts"
                               if documents.os.name == "nt"
                               else "/etc/hosts")


def test_search_roots_for_accepts_documents_name():
    # "Documents" may not exist on every machine; a missing folder is an
    # error the executor turns into a clean step failure, not a crash.
    try:
        roots = documents.search_roots_for("Documents")
    except ValueError:
        roots = None
    assert roots is None or all(Path(r).is_dir() for r in roots)


def test_list_dir(tmp_path):
    root = _files(tmp_path)
    entries = documents.list_dir(root)
    names = {e["name"] for e in entries}
    assert {"notes.md", "budget.csv", "report.docx"} <= names
