import pytest

from feishu_rag.models import Chunk, RetrievalScope
from feishu_rag.rag import RagService
from feishu_rag.store import IndexStore, PreparedDocument


@pytest.fixture
def service():
    store = IndexStore(":memory:")
    fixtures = (
        ("a", "731024 PFMEA", "open", "current"),
        ("b", "731024 PFMEA", "open", "current"),
        ("c", "HJR731024D LCM段电测作业指导书A1", "open", "current"),
        ("d", "HJR731024D 控制计划", "open", "current"),
        ("e", "731024 LCM段电测旧稿", "open", "superseded"),
        ("f", "731024 受限资料", "closed", "current"),
        ("g", "1731024 LCM段电测", "open", "current"),
    )
    store.apply_document_snapshot([
        PreparedDocument(key, title, key, key, (Chunk(key, key, title, "现行资料正文示例。"),),
                         space_id=space, lifecycle_state=state, markdown="# 正文\n\n现行资料正文示例。")
        for key, title, space, state in fixtures
    ])
    yield RagService(store, object())
    store.close()


SCOPE = RetrievalScope(allowed_space_ids=frozenset({"open"}))


def test_catalog_lists_unique_current_visible_exact_part_titles(service):
    a = service.answer("请你输出有关731024型号的资料", SCOPE)
    assert a.status == "answerable"
    assert a.text.count("731024 PFMEA") == 1
    assert "LCM段电测作业指导书A1" in a.text and "控制计划" in a.text
    assert not any(x in a.text for x in ("旧稿", "受限资料", "1731024"))
    assert not a.filename


def test_catalog_filters_followup_to_requested_process_without_sending_full_text(service):
    a = service.answer("那有关731024D LCM段电测的资料呢？", SCOPE)
    assert a.status == "answerable"
    assert "LCM段电测作业指导书A1" in a.text
    assert "PFMEA" not in a.text and "控制计划" not in a.text
    assert not a.filename


def test_catalog_does_not_return_all_docs_when_requested_process_is_missing(service):
    a = service.answer("731024 有关液晶封装的资料", SCOPE)
    assert a.status == "missing"
    assert "控制计划" not in a.text


def test_explicit_fulltext_keeps_existing_route(service):
    a = service.answer("请把《HJR731024D LCM段电测作业指导书A1》的完整内容发给我", SCOPE)
    assert a.status == "answerable" and "现行资料正文示例" in a.text
