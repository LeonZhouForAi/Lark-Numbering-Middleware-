from pathlib import Path
import pytest

from feishu_rag.ingest import index_preconverted_document
from feishu_rag.store import IndexStore


def test_preconverted_unsupported_original_is_cached_once(tmp_path):
    original = tmp_path / "087027D黑屏报告.pptx"
    original.write_bytes(b"original-presentation")
    store = IndexStore(tmp_path / "index.sqlite3")
    try:
        text = "# 黑屏报告\n\n## 原因\n连接松脱。\n"
        assert index_preconverted_document(original, tmp_path, store, text, ("图片待核",))
        revision = store.knowledge_revision()
        assert not index_preconverted_document(original, tmp_path, store, text, ("图片待核",))
        assert store.knowledge_revision() == revision
        assert store.count_documents() == 1
        assert store.search("黑屏报告")
        assert index_preconverted_document(original, tmp_path, store, text + "\n补充验证结果。", ())
        assert store.count_documents() == 1
        assert store.knowledge_revision() > revision
    finally:
        store.close()


def test_preconverted_empty_or_external_original_does_not_mutate(tmp_path):
    import pytest
    store = IndexStore(tmp_path / "index.sqlite3")
    original = tmp_path / "empty.doc"
    original.write_bytes(b"doc")
    try:
        with pytest.raises(ValueError):
            index_preconverted_document(original, tmp_path, store, " ", ())
        with pytest.raises(ValueError):
            index_preconverted_document(original, tmp_path / "other", store, "# 正文", ())
        assert store.count_documents() == 0
    finally:
        store.close()


def test_preconverted_new_version_retires_old_markdown(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite3")
    try:
        old, new = tmp_path / "HBW-GC-LCM-WI-043 指引A1.doc", tmp_path / "HBW-GC-LCM-WI-043 指引A2.doc"
        old.write_bytes(b"old")
        new.write_bytes(b"new")
        index_preconverted_document(old, tmp_path, store, "# 旧指引\n内容", ())
        index_preconverted_document(new, tmp_path, store, "# 新指引\n新内容", ())
        states = dict(store.connection.execute("SELECT title,lifecycle_state FROM documents"))
        assert states[old.stem] == "superseded"
        assert states[new.stem] == "current"
        assert store.fulltext_candidates(old.stem) == []
        assert len(store.fulltext_candidates("HBW-GC-LCM-WI-043")) == 1
    finally:
        store.close()


def test_preconverted_xlsx_retains_structured_facts(tmp_path):
    from openpyxl import Workbook
    p = tmp_path / "各岗位标准UPPH.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "各岗位标准UPPH"
    sheet.append(["序号", "工段", "工序", "UPH"])
    sheet.append([1, "切割", "Cell AOI2线开机", 450])
    workbook.save(p)
    store = IndexStore(tmp_path / "index.sqlite3")
    try:
        index_preconverted_document(p, tmp_path, store, "# 工时\n450", ())
        assert store.connection.execute("SELECT numeric_value FROM structured_facts").fetchone()[0] == 450
    finally:
        store.close()


def test_regular_directory_refresh_preserves_preconverted_sources(tmp_path):
    from feishu_rag.ingest import index_directory
    store = IndexStore(tmp_path / "index.sqlite3")
    p = tmp_path / "087027D黑屏报告.pptx"
    p.write_bytes(b"presentation")
    md = "# 087027D黑屏报告\n\n## 原因\n排线松脱。"
    try:
        index_preconverted_document(p, tmp_path, store, md, ())
        revision = store.knowledge_revision()
        assert index_directory(tmp_path, store, chunk_strategy_version="hybrid-v4") == 0
        assert store.knowledge_revision() == revision
        assert store.fulltext_candidates(p.stem)[0]["markdown"] == md
    finally:
        store.close()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_generated_filename_header_is_not_in_retrieval_content(tmp_path, newline):
    p = tmp_path / "internal-file-087027D.pptx"
    p.write_bytes(b"presentation")
    store = IndexStore(tmp_path / "index.sqlite3")
    try:
        index_preconverted_document(p, tmp_path, store, f"# {p.stem}{newline}{newline}## 黑屏{newline}排线松脱。", ())
        contents = [row[0] for row in store.connection.execute("SELECT content FROM chunks")]
        assert all(p.stem not in content for content in contents)
    finally:
        store.close()


def test_manifest_loader_preserves_markdown_line_endings(tmp_path, monkeypatch):
    import hashlib
    import json
    import runpy
    import sys
    original = tmp_path / "report.pptx"
    original.write_bytes(b"presentation")
    markdown = tmp_path / "report.md"
    body = "# report\r\n\r\n完整正文\r\n".encode("utf-8")
    markdown.write_bytes(body)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{
        "source": original.name, "markdown": markdown.name,
        "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "markdown_sha256": hashlib.sha256(body).hexdigest(),
    }]}), encoding="utf-8")
    db = tmp_path / "index.sqlite3"
    monkeypatch.setattr(sys, "argv", ["index_preconverted.py", str(manifest), "--root", str(tmp_path), "--db", str(db)])
    runpy.run_path(str(Path(__file__).parents[1] / "scripts/index_preconverted.py"), run_name="__main__")
    store = IndexStore(db)
    try:
        assert store.connection.execute("SELECT markdown FROM document_markdown").fetchone()[0].encode() == body
    finally:
        store.close()
