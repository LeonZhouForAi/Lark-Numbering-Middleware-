import pytest

from feishu_rag.models import Chunk, RetrievalScope, SearchResult
from feishu_rag.store import IndexStore, _core_terms, _meaningful_query


@pytest.mark.parametrize("question,keywords", [
    ("COG和FOG有什么区别", "COG FOG"),
    ("光学贴合为什么会产生气泡", "光学贴合 气泡"),
    ("新员工工艺培训如何安排", "新员工工艺培训"),
])
def test_question_shells_do_not_dilute_core_terms(question, keywords):
    assert _core_terms(question) == _core_terms(keywords)


@pytest.fixture
def store(tmp_path):
    index = IndexStore(tmp_path / "colloquial.sqlite3")
    for key, title, content in (
        ("bond", "邦定工序", "COG 将驱动 IC 连接到玻璃基板；FOG 将 FPC 连接到玻璃端子。"),
        ("bubble", "贴合异常", "光学贴合气泡的原因包括异物、排气不足及胶层状态异常。"),
        ("training", "工艺学习手册", "新员工工艺培训：第一天认识流程，第二天学习清洁，第三天练习邦定。"),
        ("travel", "差旅报销", "请填写出差申请单，车票经审批后报销。"),
    ):
        index.upsert_document(key, title, key, "v1", [Chunk(key, key, title, content)])
    yield index
    index.close()


@pytest.mark.parametrize("question,expected", [
    ("COG和FOG有什么区别", "bond"),
    ("光学贴合为什么会产生气泡", "bubble"),
    ("新员工工艺培训如何安排", "training"),
    ("麻烦帮我查一下光学贴合为什么会产生气泡呢？", "bubble"),
    ("请帮我查一下COG跟FOG有啥区别啊？", "bond"),
])
def test_colloquial_question_retrieves_evidence(store, question, expected):
    results = store.search(question)
    assert results
    assert results[0].chunk.id == expected


@pytest.mark.parametrize("question", [
    "请问有什么区别呢？", "麻烦帮我查一下", "量子芯片退火温度怎么设置", "火星基地怎么申请报销",
])
def test_empty_or_unrelated_question_is_not_matched(store, question):
    assert store.search(question) == []


@pytest.mark.parametrize("subject", ["055010D 工时 1026", "不能报销", "不需要老化", "压力0.5MPa", "所有权", "操作要点", "安排表", "酒吧"])
def test_colloquial_cleanup_preserves_business_terms(subject):
    cleaned = _meaningful_query(f"请帮我查一下{subject}？")
    assert subject.casefold() in cleaned


def test_arrangement_as_a_business_noun_is_preserved():
    assert "安排表" in _meaningful_query("如何安排表")


def test_colloquial_search_without_fts(store):
    store._fts_available = False
    results = store.search("COG和FOG有什么区别")
    assert results
    assert results[0].chunk.id == "bond"


def test_joined_concepts_do_not_require_artificial_boundary_bigrams(store):
    for i in range(60):
        key = f"background-{i}"
        store.upsert_document(key, "学习参考", key, "v1", [
            Chunk(key, key, "学习参考", ("工艺说明。", "培训基础。", "新员工须知。")[i % 3]),
        ])
    store.upsert_document(
        "training", "工艺学习手册", "training", "v2",
        [Chunk("training", "training", "工艺学习手册", "新员工学习路径。培训与上岗认证分五天进行。")],
    )
    results = store.search("新员工工艺培训如何安排")
    assert results
    assert results[0].chunk.id == "training"


def test_unknown_entity_is_not_removed_as_a_word_boundary(store):
    assert store.search("火星基地工艺培训如何安排") == []


def test_boundary_detection_does_not_use_out_of_scope_documents(store):
    store.connection.execute("UPDATE documents SET space_id = source_id")
    store.connection.commit()
    assert store.search("新员工工艺培训如何安排", scope=RetrievalScope(frozenset({"travel"}))) == []


def test_context_expansion_adds_chapter_body_and_neighbor_only_from_primary_source(store):
    chunks = [
        Chunk("contents", "manual", "工艺学习手册", "新员工工艺培训见五天学习路径。", page=4),
        Chunk("lam", "manual", "工艺学习手册", "5. LAM 光学贴合\n气泡控制。", page=26),
        Chunk("causes", "manual", "工艺学习手册", "气泡原因：真空不足、异物和前沿失稳。", page=27),
        Chunk("plan", "manual", "工艺学习手册", "10. 培训与上岗认证\n五天学习路径：第一天认识结构。", page=49),
    ]
    store.upsert_document("manual", "工艺学习手册", "manual", "v1", chunks)
    results = [SearchResult(chunks[0], 0.7), SearchResult(chunks[1], 0.6)]
    expanded = store.expand_context("新员工工艺培训如何安排", results)
    assert "plan" in {r.chunk.id for r in expanded}
    assert "causes" in {r.chunk.id for r in expanded}
    assert all(r.chunk.source_id == "manual" for r in expanded)
    assert len(expanded) <= len(results) + 6
    assert len({r.chunk.id for r in expanded}) == len(expanded)


def test_context_expansion_cannot_bypass_scope_or_old_version_filter(store):
    chunks = [Chunk("old", "manual", "手册", "培训正文。", page=49)]
    store.upsert_document("manual", "手册", "manual", "v1", chunks)
    seed = SearchResult(Chunk("seed", "manual", "手册", "培训目录。", page=48), 0.7)
    scope = RetrievalScope(frozenset({"other-space"}))
    assert store.expand_context("培训", [seed], scope=scope) == [seed]
    store.connection.execute("UPDATE documents SET lifecycle_state='superseded' WHERE source_id='manual'")
    store.connection.commit()
    assert store.expand_context("培训", [seed]) == [seed]
    assert store.expand_context("培训", []) == []
