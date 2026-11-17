import json
import sqlite3
from dataclasses import replace
from unittest.mock import Mock

import pytest

from feishu_rag.models import Chunk, RetrievalScope
from feishu_rag.fulltext import markdown_section, markdown_toc
from feishu_rag.rag import RagService, UNSAFE_ANSWER, UPDATING_ANSWER
from feishu_rag.store import IndexStore, PreparedDocument


@pytest.fixture
def store(tmp_path):
    instance = IndexStore(tmp_path / "index.sqlite3")
    yield instance
    instance.close()


def document(source="a", title="087027D黑屏不良分析报告8-28.pptx", markdown="# 报告\n\n正文\n", **kwargs):
    return PreparedDocument(
        source, title, title, kwargs.pop("checksum", "hash-1"),
        (Chunk(source + "-1", source, title, "普通检索内容"),),
        markdown=markdown, **kwargs,
    )


def service(store):
    llm = Mock()
    llm.complete_json.side_effect = AssertionError("fulltext must not call LLM")
    return RagService(store, llm), llm


def test_old_database_migration_keeps_documents(tmp_path):
    path = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE documents(source_id TEXT PRIMARY KEY,title TEXT NOT NULL,path TEXT NOT NULL,checksum TEXT NOT NULL,updated_at REAL NOT NULL)")
    connection.execute("INSERT INTO documents VALUES('old','旧资料','old.txt','old-hash',0)")
    connection.commit()
    connection.close()
    store = IndexStore(path)
    try:
        assert store.connection.execute("SELECT title FROM documents").fetchone()[0] == "旧资料"
        assert store.connection.execute("SELECT count(*) FROM document_markdown").fetchone()[0] == 0
    finally:
        store.close()


def test_snapshot_persists_markdown_and_backfills_same_checksum(store):
    original = document(markdown=None)
    store.apply_document_snapshot([original])
    assert store.fulltext_candidates("087027D")[0]["markdown"] is None
    revision = store.knowledge_revision()
    stored = replace(original, markdown="# exact\r\n\r\n[来源](https://example.com)\n", conversion_warnings=("图片未解析",))
    assert store.apply_document_snapshot([stored]) == (1, 0)
    row = store.fulltext_candidates("087027D")[0]
    assert row["markdown"] == stored.markdown
    assert json.loads(row["conversion_warnings"]) == ["图片未解析"]
    assert row["converter_version"]
    assert store.knowledge_revision() == revision + 1
    assert store.apply_document_snapshot([stored]) == (0, 0)


def test_metadata_only_preserves_markdown_and_changed_source_removes_it(store):
    original = document()
    store.apply_document_snapshot([original])
    store.apply_document_snapshot([replace(original, chunks=None, markdown=None, parser_version="new")])
    assert store.fulltext_candidates("087027D")[0]["markdown"] == original.markdown
    store.apply_document_snapshot([replace(original, checksum="hash-2", markdown=None)])
    assert store.fulltext_candidates("087027D")[0]["markdown"] is None


def test_snapshot_failure_preserves_previous_markdown(store):
    original = document()
    store.apply_document_snapshot([original])
    with pytest.raises(sqlite3.IntegrityError):
        store.apply_document_snapshot([
            replace(original, checksum="hash-2", markdown="new"),
            PreparedDocument(
                "bad", "bad", "bad", "hash", (Chunk("a-1", "bad", "bad", "bad"),), markdown="bad"
            ),
        ])
    assert store.fulltext_candidates("087027D")[0]["markdown"] == original.markdown


def test_scope_lifecycle_checksum_and_delete_are_enforced(store):
    store.apply_document_snapshot([
        document("a", space_id="allowed"),
        document("b", title="087027D旧版报告", lifecycle_state="superseded", space_id="allowed"),
        document("c", title="087027D冲突报告", lifecycle_state="conflict", space_id="allowed"),
        document("d", title="087027D其他报告", space_id="denied"),
    ])
    assert len(store.fulltext_candidates("087027D", RetrievalScope(frozenset({"allowed"})))) == 1
    assert store.fulltext_candidates("087027D", RetrievalScope(frozenset())) == []
    assert store.fulltext_candidates("087027D", RetrievalScope(frozenset({"none"}))) == []
    store.connection.execute("UPDATE document_markdown SET checksum='wrong' WHERE source_id='a'")
    store.connection.commit()
    assert store.fulltext_candidates("087027D", RetrievalScope(frozenset({"allowed"})))[0]["markdown"] is None
    store.connection.execute("DELETE FROM documents WHERE source_id='a'")
    store.connection.commit()
    assert store.connection.execute("SELECT count(*) FROM document_markdown WHERE source_id='a'").fetchone()[0] == 0


@pytest.mark.parametrize("question", ["把087027D黑屏不良分析报告完整发给我", "详细介绍087027D黑屏分析报告", "全文087027D", "完整输出087027D黑屏不良分析报告", "详细输出087027D黑屏报告", "请把087027D黑屏报告详细发给我"])
def test_short_fulltext_exact_original_without_llm(store, question):
    body = "# 报告\r\n\r\n正文[1]\r\n\n## 来源\n[原文](https://example.com/report)\n\n尾部\n"
    store.apply_document_snapshot([document(markdown=body)])
    rag, llm = service(store)
    answer = rag.answer(question)
    assert answer.text == body
    assert answer.markdown is None
    llm.complete_json.assert_not_called()


def test_long_markdown_attachment_exact_with_bounded_toc_and_warnings(store):
    body = "\n".join(f"## 第{i}节\n" + "内容" * 150 for i in range(30))
    store.apply_document_snapshot([document(title='087027D:报告?<>.pptx', markdown=body, conversion_warnings=("图片未解析",))])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert answer.markdown == body
    assert answer.filename.endswith(".md")
    assert not any(c in answer.filename for c in '<>:"/\\|?*')
    assert "图片未解析" in answer.text
    assert "第0节" in answer.text and "第20节" not in answer.text
    assert len(answer.text) < 3500


def test_short_conversion_warning_is_visible(store):
    store.apply_document_snapshot([document(conversion_warnings=("图片未解析",))])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert "图片未解析" in answer.text
    assert answer.text.endswith("# 报告\n\n正文\n")


def test_ambiguous_identifier_requires_one_title(store):
    store.apply_document_snapshot([document(), document("b", title="087027D黑屏分析报告9-02.pptx")])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert answer.status == "ambiguous"
    assert "8-28" in answer.text and "9-02" in answer.text
    assert answer.markdown is None


def test_missing_preprocessed_markdown_not_synthesized_from_chunks(store):
    store.apply_document_snapshot([document(markdown=None)])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert answer.status == "insufficient"
    assert "尚未" in answer.text
    assert "普通检索内容" not in answer.text


def test_wrong_model_never_selected(store):
    store.apply_document_snapshot([document()])
    rag, _ = service(store)
    assert rag.answer("999999D黑屏报告全文").status == "missing"


def test_generic_business_detail_uses_normal_rag(store):
    rag, llm = service(store)
    store.search = Mock(return_value=[])
    answer = rag.answer("详细介绍报销流程需要什么手续")
    assert answer.status == "missing"
    store.search.assert_called_once()


def test_detail_question_with_year_does_not_request_document(store):
    rag, _ = service(store)
    store.search = Mock(return_value=[])
    rag.answer("详细介绍2026年报销流程需要什么手续")
    store.search.assert_called_once()


def test_detail_question_about_model_cause_remains_business_question(store):
    store.apply_document_snapshot([document()])
    rag, _ = service(store)
    store.search = Mock(return_value=[])
    rag.answer("详细介绍087027D黑屏产生的原因")
    store.search.assert_called_once()


def test_identifier_does_not_override_contradictory_document_topic(store):
    store.apply_document_snapshot([document()])
    rag, _ = service(store)
    answer = rag.answer("087027D白点分析报告全文")
    assert answer.status == "missing"
    assert answer.markdown is None


def test_title_without_model_matches_document_and_scope_is_not_bypassed(store):
    store.apply_document_snapshot([document(title="采购管理制度.docx", space_id="private")])
    rag, _ = service(store)
    assert rag.answer("完整输出采购管理制度").text == "# 报告\n\n正文\n"
    denied = rag.answer("完整输出采购管理制度", RetrievalScope(frozenset({"public"})))
    assert denied.status == "missing"
    assert denied.markdown is None


def test_changed_document_markdown_replaces_old_body(store):
    original = document()
    store.apply_document_snapshot([original])
    store.apply_document_snapshot([replace(original, checksum="hash-2", markdown="new body\n")])
    assert store.fulltext_candidates("087027D")[0]["markdown"] == "new body\n"


def test_scope_metadata_change_bumps_revision(store):
    original = document(space_id="first")
    store.apply_document_snapshot([original])
    revision = store.knowledge_revision()
    store.apply_document_snapshot([replace(original, space_id="second", markdown=None, chunks=None)])
    assert store.knowledge_revision() == revision + 1
    assert store.fulltext_candidates("087027D", RetrievalScope(frozenset({"first"}))) == []


def test_fulltext_over_upload_limit_is_not_truncated_or_attached(store):
    store.apply_document_snapshot([document(markdown="a" * (30 * 1024 * 1024 + 1))])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert answer.status == "insufficient"
    assert "30 MiB" in answer.text
    assert answer.markdown is None


@pytest.mark.parametrize("secret", ["password=Abcd123456789", "ｐａｓｓｗｏｒｄ＝Abcd123456789"])
def test_secret_refusal_applies_to_raw_fulltext(store, secret):
    store.apply_document_snapshot([document(markdown="# 报告\n" + secret + "\n")])
    rag, _ = service(store)
    answer = rag.answer("087027D全文")
    assert answer.text == UNSAFE_ANSWER
    assert answer.markdown is None


def test_revision_change_retries_and_refuses_stale_artifact(store):
    store.apply_document_snapshot([document(markdown="内容" * 2000)])
    rag, _ = service(store)
    store.knowledge_revision = Mock(side_effect=[1, 2, 2, 3])
    answer = rag.answer("087027D全文")
    assert answer.text == UPDATING_ANSWER
    assert answer.markdown is None


def test_chapter_request_does_not_return_whole_document(store):
    store.apply_document_snapshot([document()])
    rag, _ = service(store)
    answer = rag.answer("详细介绍087027D报告的原因分析章节")
    assert answer.status == "ambiguous"
    assert answer.markdown is None


@pytest.mark.parametrize("question", [
    "请完整展开《087027D黑屏不良分析报告8-28.pptx》的“原因分析”章节",
    "完整展开087027D黑屏报告的原因分析章节",
    "087027D黑屏报告的原因分析章节完整展开",
])
def test_exact_quoted_chapter_preserves_bytes_and_child_headings_without_llm(store, question):
    chapter = "## 原因分析\r\n\r\n内容[1]\r\n### 子原因\r\n[原文](https://example.com)\r\n\r\n"
    store.apply_document_snapshot([document(markdown="# 报告\r\n前言\r\n" + chapter + "## 结论\r\n结尾\r\n")])
    rag, llm = service(store)
    answer = rag.answer(question)
    assert answer.text == chapter
    assert answer.markdown is None
    llm.complete_json.assert_not_called()


def test_setext_chapter_and_fenced_fake_headings(store):
    chapter = "原因分析\n---\n内容\n```md\n## 原因分析\n```\n### 子原因\n内容\n"
    store.apply_document_snapshot([document(markdown="# 报告\n" + chapter + "结论\n---\n尾部\n")])
    rag, _ = service(store)
    answer = rag.answer("完整展开《087027D黑屏不良分析报告8-28.pptx》的“原因分析”章节")
    assert answer.text == chapter


@pytest.mark.parametrize("body", ["## 结论\n正文\n", "## 原因分析\nfirst\n## 原因分析\nsecond\n"])
def test_absent_or_repeated_heading_asks_with_toc(store, body):
    store.apply_document_snapshot([document(markdown=body)])
    rag, _ = service(store)
    answer = rag.answer("完整展开《087027D黑屏不良分析报告8-28.pptx》的“原因分析”章节")
    assert answer.status == "ambiguous"
    assert "目录" in answer.text
    assert "结论" in answer.text or "原因分析" in answer.text
    assert answer.markdown is None


def test_missing_chapter_never_exposes_secret_heading_in_toc(store):
    store.apply_document_snapshot([document(title="report.md", markdown="# report\n\n## password=Abcd123456789\nsecret body\n")])
    rag, llm = service(store)
    answer = rag.answer('完整展开《report》的“missing”章节')
    assert answer.text == UNSAFE_ANSWER
    assert "Abcd123456789" not in answer.text
    assert answer.markdown is None
    llm.complete_json.assert_not_called()


def test_markitdown_slide_markers_produce_page_directory_not_repeated_notes():
    body = "# report\n<!-- Slide number: 1 -->\nfirst\n### Notes:\nnote one\n<!-- Slide number: 2 -->\nsecond\n### Notes:\nnote two\n"
    toc = markdown_toc(body)
    assert "第1页" in toc and "第2页" in toc
    assert "Notes" not in toc
    assert "<!-- Slide number:" in body


def test_markitdown_page_section_preserves_crlf_and_ignores_fenced_marker():
    page = "<!-- Slide number: 3 -->\r\nthird page\r\n### Notes:\r\nnote\r\n```html\r\n<!-- Slide number: 99 -->\r\n```\r\nchild text\r\n"
    body = "# report\r\n<!-- Slide number: 2 -->\r\nsecond\r\n" + page + "<!-- Slide number: 4 -->\r\nfourth\r\n"
    assert markdown_section(body, "第3页") == page
    assert "第99页" not in markdown_toc(body)
    assert markdown_section(body, "第99页") is None


@pytest.mark.parametrize("body", ["short\n", "内容" * 2000], ids=["short", "long"])
def test_fulltext_answers_include_delivery_snapshot_metadata(store, body):
    original = document(markdown=body, space_id="private")
    store.apply_document_snapshot([original])
    scope = RetrievalScope(frozenset({"private"}))
    rag, _ = service(store)
    answer = rag.answer("087027D全文", scope)
    assert answer.document_source_id == original.source_id
    assert answer.document_checksum == original.checksum
    assert answer.knowledge_revision == store.knowledge_revision()
    assert answer.document_scope == scope
    assert store.fulltext_snapshot_valid(answer.document_source_id, answer.document_checksum, answer.knowledge_revision, scope)


@pytest.mark.parametrize("change", ["delete", "revision", "permission", "checksum", "conflict", "missing-markdown"])
def test_delivery_snapshot_rejects_live_changes(store, change):
    original = document(space_id="private")
    store.apply_document_snapshot([original])
    revision = store.knowledge_revision()
    scope = RetrievalScope(frozenset({"private"}))
    assert store.fulltext_snapshot_valid("a", "hash-1", revision, scope)
    if change == "delete":
        store.connection.execute("DELETE FROM documents WHERE source_id='a'")
    elif change == "revision":
        store.connection.execute("UPDATE knowledge_state SET revision=revision+1")
    elif change == "permission":
        store.connection.execute("UPDATE documents SET space_id='denied' WHERE source_id='a'")
    elif change == "checksum":
        store.connection.execute("UPDATE documents SET checksum='hash-2' WHERE source_id='a'")
    elif change == "conflict":
        store.connection.execute("UPDATE documents SET lifecycle_state='conflict' WHERE source_id='a'")
    else:
        store.connection.execute("DELETE FROM document_markdown WHERE source_id='a'")
    store.connection.commit()
    assert not store.fulltext_snapshot_valid("a", "hash-1", revision, scope)


def test_delivery_snapshot_rejects_empty_scope(store):
    store.apply_document_snapshot([document()])
    assert not store.fulltext_snapshot_valid("a", "hash-1", store.knowledge_revision(), RetrievalScope(frozenset()))
