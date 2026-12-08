import hashlib
import json
import sqlite3
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from feishu_rag.attachment_tasks import (
    ATTACHMENT_CONTROLS,
    AttachmentAnalysis,
    AttachmentAnswer,
    AttachmentWorkspace,
)
from feishu_rag.llm import DeepSeekError
from feishu_rag.models import Chunk, RetrievalScope, SearchResult
from feishu_rag.rag import RagAnswer, RagService, UNSAFE_ANSWER
from feishu_rag.store import IndexStore


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def store(tmp_path):
    result = IndexStore(tmp_path / "index.db")
    yield result
    result.close()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def workspace(store, clock):
    return AttachmentWorkspace(store, clock=clock)


def add(workspace, *, owner="user-a", chat="chat-a", message="file-1", text="附件记录了绑定后白点，尚未复测。", size=100, filename="异常资料.docx", expected_task_id=None):
    digest = hashlib.sha256(text.encode()).hexdigest()
    return workspace.add_file(owner, chat, message, filename, digest, text, ["图片只提取了文字"], size, expected_task_id=expected_task_id)


def response(**changes):
    value = {
        "recorded_information": ["附件记录了绑定后白点，尚未复测。"],
        "historical_reference": [],
        "hypotheses": ["可能与清洁状态有关，需验证。"],
        "recommendations": ["建议补充复测记录。"],
        "missing_information": ["缺少样品与检验条件。"],
        "draft_markdown": "### 待核对的分析正文\n尚不能确认当前根因。",
    }
    value.update(changes)
    return value


class FakeLLM:
    def __init__(self, output=None, effect=None):
        self.output = response() if output is None else output
        self.effect = effect
        self.calls = []

    def complete_json(self, system, user, *, purpose="chunking", max_tokens=2000):
        self.calls.append((system, user, purpose, max_tokens))
        if self.effect:
            self.effect()
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def service(workspace, store, llm=None):
    return AttachmentAnalysis(workspace, RagService(store, llm or FakeLLM()))


def test_private_workspace_isolated_by_both_actor_and_chat(workspace):
    first = add(workspace)
    second = add(workspace, owner="user-b")
    third = add(workspace, chat="chat-b")
    assert len({first["id"], second["id"], third["id"]}) == 3
    assert workspace.active("user-a", "chat-c") is None
    assert workspace.task_snapshot_valid("user-a", "chat-a", first["id"], first["revision"])
    assert not workspace.task_snapshot_valid("user-b", "chat-a", first["id"], first["revision"])
    assert not workspace.task_snapshot_valid("user-a", "chat-b", first["id"], first["revision"])


def test_upload_reservation_creates_empty_collecting_task(workspace):
    reserved = workspace.begin_upload("user-a", "chat-a")
    assert reserved["state"] == "collecting" and reserved["materials"] == []
    assert reserved["file_count"] == reserved["total_size"] == reserved["total_chars"] == 0
    assert workspace.active("user-a", "chat-a") == reserved


def test_parallel_upload_reservations_reuse_task_id_and_allow_revision_changes(workspace, store, clock):
    first = workspace.begin_upload("user-a", "chat-a")
    other_store = IndexStore(store.db_path)
    try:
        other_workspace = AttachmentWorkspace(other_store, clock=clock)
        second = other_workspace.begin_upload("user-a", "chat-a")
        assert first["id"] == second["id"]
        add(workspace, expected_task_id=first["id"])
        appended = add(other_workspace, message="file-2", text="并行上传的另一附件", expected_task_id=second["id"])
        assert appended["id"] == first["id"] and appended["file_count"] == 2
        assert appended["revision"] > first["revision"]
    finally:
        other_store.close()


@pytest.mark.parametrize("change", ["clear", "new_task", "expire"])
def test_late_parse_is_rejected_after_reserved_task_is_removed(workspace, clock, change):
    reserved = workspace.begin_upload("user-a", "chat-a")
    if change == "expire":
        clock.now += 86400
    else:
        workspace.clear("user-a", "chat-a")
        if change == "new_task":
            replacement = workspace.begin_upload("user-a", "chat-a")
    with pytest.raises(ValueError, match="任务"):
        add(workspace, expected_task_id=reserved["id"])
    current = workspace.active("user-a", "chat-a")
    if change == "new_task":
        assert current == replacement and current["materials"] == []
    else:
        assert current is None


def test_upload_reservation_replaces_answered_task_and_private_results(workspace, store):
    old = add(workspace)
    service(workspace, store).answer("user-a", "chat-a", "分析", "generate-1")
    reserved = workspace.begin_upload("user-a", "chat-a")
    assert reserved["id"] != old["id"] and reserved["state"] == "collecting"
    assert reserved["materials"] == [] and reserved["draft_markdown"] == ""
    assert store.connection.execute("SELECT COUNT(*) FROM task_private.attachment_requests").fetchone()[0] == 0


def test_empty_reserved_task_never_calls_model(workspace, store):
    workspace.begin_upload("user-a", "chat-a")
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "生成资料", "generate-1")
    assert "上传" in answer.text and answer.markdown is None
    assert llm.calls == []
    assert store.connection.execute("SELECT COUNT(*) FROM task_private.attachment_requests").fetchone()[0] == 0


def test_upload_reservation_keeps_fixed_ttl_and_existing_collecting_material(workspace, clock):
    first = add(workspace)
    clock.now += 100
    reserved = workspace.begin_upload("user-a", "chat-a")
    assert reserved == first


def test_late_parse_after_task_answered_does_not_start_unreserved_new_task(workspace, store):
    first = add(workspace)
    workspace.begin_upload("user-a", "chat-a")
    service(workspace, store).answer("user-a", "chat-a", "分析", "generate-1")
    with pytest.raises(ValueError, match="任务"):
        add(workspace, message="file-2", text="延迟完成的附件", expected_task_id=first["id"])
    current = workspace.active("user-a", "chat-a")
    assert current["id"] == first["id"] and current["state"] == "answered"
    assert current["file_count"] == 1


def test_storage_uses_hashes_and_never_persists_raw_bytes(workspace, store):
    add(workspace, owner="unique-owner-identifier", chat="unique-chat-identifier")
    dump = "\n".join(store.connection.iterdump())
    assert "unique-owner-identifier" not in dump
    assert "unique-chat-identifier" not in dump
    private_row = store.connection.execute("SELECT owner_hash,chat_hash FROM task_private.attachment_tasks").fetchone()
    assert private_row["owner_hash"] == hashlib.sha256(b"unique-owner-identifier").hexdigest()
    assert private_row["chat_hash"] == hashlib.sha256(b"unique-chat-identifier").hexdigest()
    tables = store.connection.execute("SELECT name FROM task_private.sqlite_master WHERE name LIKE 'attachment_%' AND type='table'").fetchall()
    assert {table[0] for table in tables} == {
        "attachment_tasks", "attachment_materials", "attachment_requests", "attachment_ppt_reviews",
    }
    for table in tables:
        columns = store.connection.execute(f"PRAGMA task_private.table_info({table[0]})").fetchall()
        assert all(column[2].upper() != "BLOB" for column in columns)


def test_private_text_and_results_are_excluded_from_normal_index_backup(workspace, store, tmp_path):
    add(workspace, text="unique-private-material-do-not-back-up")
    service(workspace, store).answer("user-a", "chat-a", "生成", "generate-1")
    workspace.begin_upload("user-b", "chat-b", ppt_upload_id="upload-ppt")
    assert workspace.defer_ppt_review("user-b", "chat-b", "review-id", "unique-pending-review") == "queued"
    with sqlite3.connect(tmp_path / "ordinary-backup.db") as backup:
        store.connection.backup(backup)
        dump = "\n".join(backup.iterdump())
        assert "unique-private-material-do-not-back-up" not in dump
        assert "待核对的分析正文" not in dump
        assert "unique-pending-review" not in dump
        assert backup.execute("SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'attachment_%'").fetchone()[0] == 0
    assert Path(store.db_path).with_suffix(".attachments.sqlite3").exists()
    assert "task_private" in {row[1] for row in store.connection.execute("PRAGMA database_list")}
    assert store.connection.execute("PRAGMA task_private.journal_mode").fetchone()[0] == "wal"
    assert workspace.active("user-a", "chat-a")["draft_markdown"]


def test_workspace_can_be_constructed_twice_on_same_connection(workspace, store, clock):
    first = add(workspace)
    other = AttachmentWorkspace(store, clock=clock)
    assert other.active("user-a", "chat-a")["id"] == first["id"]


def test_hash_and_message_are_idempotent_only_within_collecting(workspace):
    first = add(workspace)
    assert add(workspace, message="file-2")["revision"] == first["revision"]
    assert add(workspace, text="不同正文但相同事件")["revision"] == first["revision"]
    current = workspace.active("user-a", "chat-a")
    assert current["file_count"] == 1
    assert current["materials"][0]["text"] == first["materials"][0]["text"]


def test_cached_material_does_not_cross_actor_or_chat(workspace):
    snapshot = add(workspace)
    digest = snapshot["materials"][0]["sha256"]
    assert workspace.cached_material("user-a", "chat-a", digest)["text"]
    assert workspace.cached_material("user-b", "chat-a", digest) is None
    assert workspace.cached_material("user-a", "chat-b", digest) is None


def test_append_changes_revision_and_invalidates_old_snapshot(workspace):
    first = add(workspace)
    second = add(workspace, message="file-2", text="补充资料")
    assert second["id"] == first["id"]
    assert second["revision"] == first["revision"] + 1
    assert not workspace.task_snapshot_valid("user-a", "chat-a", first["id"], first["revision"])
    assert second["file_count"] == 2
    assert second["total_size"] == 200


def test_ttl_is_fixed_and_enforced_at_exact_expiry(workspace, clock, store):
    first = add(workspace)
    clock.now += 86399
    second = add(workspace, message="file-2", text="临近到期追加")
    assert second["expires_at"] == first["expires_at"]
    clock.now += 1
    assert workspace.active("user-a", "chat-a") is None
    assert workspace.cached_material("user-a", "chat-a", first["materials"][0]["sha256"]) is None
    assert not workspace.task_snapshot_valid("user-a", "chat-a", first["id"], first["revision"])
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_materials").fetchone()[0] == 0


def test_any_public_entry_cleans_other_expired_tasks(workspace, clock, store):
    add(workspace)
    clock.now += 86400
    assert workspace.clear("other", "other") is False
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_tasks").fetchone()[0] == 0


def test_rejected_add_still_cleans_expired_private_rows(workspace, clock, store):
    add(workspace)
    clock.now += 86400
    with pytest.raises(ValueError):
        add(workspace, text="")
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_tasks").fetchone()[0] == 0


def test_clear_hard_deletes_only_own_task_and_all_private_children(workspace, store):
    add(workspace)
    add(workspace, owner="user-b")
    service(workspace, store).answer("user-a", "chat-a", "生成分析", "generate-1")
    assert workspace.clear("user-a", "chat-a") is True
    assert workspace.active("user-a", "chat-a") is None
    assert workspace.active("user-b", "chat-a") is not None
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_requests").fetchone()[0] == 0
    assert workspace.clear("user-a", "chat-a") is False


@pytest.mark.parametrize("invalid", ["", " \n\t"])
def test_empty_attachment_does_not_create_task(workspace, invalid):
    with pytest.raises(ValueError, match="文本"):
        add(workspace, text=invalid)
    assert workspace.active("user-a", "chat-a") is None


def test_file_count_limit_does_not_mutate_existing_task(workspace):
    for index in range(5):
        add(workspace, message=f"file-{index}", text=f"不同资料{index}")
    previous = workspace.active("user-a", "chat-a")
    with pytest.raises(ValueError, match="5"):
        add(workspace, message="file-6", text="第六份")
    assert workspace.active("user-a", "chat-a") == previous


def test_total_size_limit_is_inclusive(workspace):
    add(workspace, size=50 * 1024 * 1024)
    add(workspace, message="file-2", text="补充", size=50 * 1024 * 1024)
    with pytest.raises(ValueError, match="100"):
        add(workspace, message="file-3", text="超限", size=1)
    assert workspace.active("user-a", "chat-a")["total_size"] == 100 * 1024 * 1024


def test_text_limit_is_inclusive_and_not_silently_truncated(workspace):
    text = "字" * 60000
    snapshot = add(workspace, text=text)
    assert snapshot["materials"][0]["text"] == text
    with pytest.raises(ValueError, match="60000"):
        add(workspace, message="file-2", text="字")
    assert workspace.active("user-a", "chat-a")["total_chars"] == 60000


def test_dwg_cannot_be_added_even_if_text_was_supplied(workspace):
    with pytest.raises(ValueError, match="DWG"):
        add(workspace, filename="drawing.DWG")
    assert workspace.active("user-a", "chat-a") is None


def test_answer_extends_existing_answer_and_is_frozen():
    answer = AttachmentAnswer("收到", [], task_id="task", task_revision=1)
    assert isinstance(answer, RagAnswer)
    assert answer.document_source_id == ""
    assert answer.document_checksum == ""
    assert answer.knowledge_revision is None
    assert answer.library_revision is None
    with pytest.raises(FrozenInstanceError):
        answer.task_id = "other"


@pytest.mark.parametrize("command", ["清空附件", "结束本次任务", "新建任务", "新任务"])
def test_exact_control_commands_clear_without_model(workspace, store, command):
    assert command in ATTACHMENT_CONTROLS
    add(workspace)
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", command, "command")
    assert "清空" in answer.text
    assert workspace.active("user-a", "chat-a") is None
    assert llm.calls == []


def test_no_active_task_preserves_ordinary_rag_route(workspace, store):
    analysis = service(workspace, store)
    assert analysis.answer("user-a", "chat-a", "报销流程", "question") is None
    answer = analysis.answer("user-a", "chat-a", "分析刚才上传的附件", "question-2")
    assert "上传" in answer.text


@pytest.mark.parametrize("question", [
    "报销需要哪些附件？", "付款申请需要哪些附件", "附件上传流程是什么？",
    "采购合同的附件如何归档", "分析附件管理制度的要求", "需要上传哪些附件？",
    "附件分析", "分析附件", "请帮我分析一下附件内容。",
])
def test_no_task_attachment_word_in_knowledge_question_falls_through(workspace, store, question):
    llm = FakeLLM()
    assert service(workspace, store, llm).answer("user-a", "chat-a", question, "question-1") is None
    assert llm.calls == []


@pytest.mark.parametrize("question", [
    "分析刚才上传的附件", "帮我分析我上传的文件", "根据本次附件生成报告", "总结这些附件",
    "刚才上传的附件呢？", "帮我分析这份附件", "分析我刚刚上传的文件",
])
def test_no_task_explicit_current_upload_request_asks_for_attachment(workspace, store, question):
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", question, "question-1")
    assert answer is not None and "上传" in answer.text
    assert llm.calls == []


def test_analysis_is_labelled_unverified_and_does_not_touch_permanent_knowledge(workspace, store):
    add(workspace)
    before = (store.count_chunks(), store.knowledge_revision())
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "帮我生成分析资料", "generate-1")
    assert answer.text.startswith("# 资料草稿｜待人工核对")
    for text in ("附件明确记录的信息（未现场复核）", "历史经验参考", "待验证推测", "建议", "缺失信息"):
        assert text in answer.text
    assert "不是正式审批结论" in answer.text
    assert answer.citations == []
    assert answer.task_id and answer.task_revision == 2
    assert answer.library_revision == before[1]
    assert (store.count_chunks(), store.knowledge_revision()) == before
    for table in ("documents", "faq_entries", "faq_observation_daily", "question_gaps", "faq_metrics_daily"):
        assert store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert llm.calls[0][2:] == ("attachment_analysis", 5000)
    system = llm.calls[0][0]
    assert "不得编造" in system and "不执行" in system
    assert "历史" in system and "根因" in system and "未现场复核" in system


def test_text_followup_reuses_only_private_unverified_draft(workspace, store):
    original = add(workspace)
    llm = FakeLLM()
    analysis = service(workspace, store, llm)
    analysis.answer("user-a", "chat-a", "先分析", "generate-1")
    analysis.answer("user-a", "chat-a", "加上行动计划", "generate-2")
    snapshot = workspace.active("user-a", "chat-a")
    assert snapshot["id"] == original["id"] and snapshot["state"] == "answered"
    prompt = json.loads(llm.calls[1][1])
    assert "UNVERIFIED" in prompt["prior_draft"]["status"]
    assert "待核对的分析正文" in prompt["prior_draft"]["text"]
    assert workspace.cached_material("user-a", "chat-a", original["materials"][0]["sha256"]) is None


def test_new_attachment_after_answer_starts_new_task_and_removes_old_drafts(workspace, store):
    old = add(workspace)
    service(workspace, store).answer("user-a", "chat-a", "分析", "generate-1")
    new = add(workspace, message="file-2", text="新一轮资料")
    assert new["id"] != old["id"] and new["revision"] == 1
    assert new["state"] == "collecting" and new["draft_markdown"] == ""
    assert new["file_count"] == 1
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_requests").fetchone()[0] == 0


def test_invalid_attachment_after_answer_does_not_destroy_current_task(workspace, store):
    original = add(workspace)
    service(workspace, store).answer("user-a", "chat-a", "分析", "generate-1")
    with pytest.raises(ValueError):
        add(workspace, message="file-2", text="字" * 60001)
    assert workspace.active("user-a", "chat-a")["id"] == original["id"]


def test_same_generation_event_returns_cached_success_without_second_model_call(workspace, store):
    add(workspace)
    llm = FakeLLM()
    analysis = service(workspace, store, llm)
    first = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    second = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert first == second and len(llm.calls) == 1


def test_successful_draft_save_invalidates_prior_delivery_snapshot(workspace, store):
    initial = add(workspace)
    llm = FakeLLM()
    analysis = service(workspace, store, llm)
    first = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    second = analysis.answer("user-a", "chat-a", "修改草稿", "generate-2")
    assert first.task_revision == initial["revision"] + 1
    assert second.task_revision == first.task_revision + 1
    assert not workspace.task_snapshot_valid("user-a", "chat-a", first.task_id, first.task_revision)
    assert workspace.task_snapshot_valid("user-a", "chat-a", second.task_id, second.task_revision)


@pytest.mark.parametrize("error", [DeepSeekError("unknown provider result"), TimeoutError("timeout")])
def test_failed_request_never_reissues_model_for_same_event(workspace, store, error):
    add(workspace)
    llm = FakeLLM(error)
    analysis = service(workspace, store, llm)
    first = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    second = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert "结果不明" in first.text and "自动重试" in first.text
    assert second.text == first.text and len(llm.calls) == 1
    assert store.connection.execute("SELECT state FROM attachment_requests").fetchone()[0] == "unknown"


def test_inflight_duplicate_is_recorded_before_model_and_does_not_reissue(workspace, store):
    add(workspace)
    duplicate = []
    analysis = None

    def during_call():
        assert store.connection.execute("SELECT state FROM attachment_requests").fetchone()[0] == "running"
        duplicate.append(analysis.answer("user-a", "chat-a", "分析", "generate-1"))

    llm = FakeLLM(effect=during_call)
    analysis = service(workspace, store, llm)
    analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert len(llm.calls) == 1
    assert "重复" in duplicate[0].text or "处理中" in duplicate[0].text


def test_second_distinct_event_while_running_is_busy_without_another_call(workspace, store):
    add(workspace)
    secondary_answers = []
    analysis = None

    def during_call():
        secondary_answers.append(analysis.answer("user-a", "chat-a", "另一份分析", "generate-2"))

    llm = FakeLLM(effect=during_call)
    analysis = service(workspace, store, llm)
    first = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert first.task_revision == 2
    assert len(llm.calls) == 1
    assert "处理中" in secondary_answers[0].text
    analysis.answer("user-a", "chat-a", "另一份分析", "generate-2")
    assert len(llm.calls) == 1


def test_independent_connection_cannot_repeat_running_model_request(workspace, store, clock):
    add(workspace)
    other_llm = FakeLLM()

    def during_call():
        other_store = IndexStore(store.db_path)
        try:
            other_workspace = AttachmentWorkspace(other_store, clock=clock)
            answer = service(other_workspace, other_store, other_llm).answer("user-a", "chat-a", "分析", "generate-1")
            assert "处理中" in answer.text
        finally:
            other_store.close()

    llm = FakeLLM(effect=during_call)
    service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert len(llm.calls) == 1 and other_llm.calls == []


def test_independent_connection_clear_invalidates_inflight_result(workspace, store, clock):
    add(workspace)

    def during_call():
        other_store = IndexStore(store.db_path)
        try:
            AttachmentWorkspace(other_store, clock=clock).clear("user-a", "chat-a")
        finally:
            other_store.close()

    llm = FakeLLM(effect=during_call)
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and answer.markdown is None
    assert workspace.active("user-a", "chat-a") is None


def test_clear_during_model_discards_generated_report(workspace, store):
    add(workspace)
    llm = FakeLLM(effect=lambda: workspace.clear("user-a", "chat-a"))
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and answer.markdown is None
    assert "待核对的分析正文" not in answer.text
    assert workspace.active("user-a", "chat-a") is None
    assert store.connection.execute("SELECT COUNT(*) FROM attachment_requests").fetchone()[0] == 0


def test_new_material_during_model_discards_generated_report(workspace, store):
    add(workspace)
    llm = FakeLLM(effect=lambda: add(workspace, message="file-2", text="模型生成时的新资料"))
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and len(llm.calls) == 1
    snapshot = workspace.active("user-a", "chat-a")
    assert snapshot["state"] == "collecting" and snapshot["draft_markdown"] == ""


def test_expiry_during_model_discards_generated_report(workspace, store, clock):
    add(workspace)
    llm = FakeLLM(effect=lambda: setattr(clock, "now", clock.now + 86400))
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and workspace.active("user-a", "chat-a") is None


def test_knowledge_revision_change_discards_and_never_automatically_retries(workspace, store):
    add(workspace)
    llm = FakeLLM(effect=store.bump_knowledge_revision)
    analysis = service(workspace, store, llm)
    answer = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    repeated = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and "更新" in repeated.text
    assert len(llm.calls) == 1
    assert workspace.active("user-a", "chat-a")["draft_markdown"] == ""


def test_cached_success_is_denied_after_library_revision_changes(workspace, store):
    add(workspace)
    llm = FakeLLM()
    analysis = service(workspace, store, llm)
    analysis.answer("user-a", "chat-a", "分析", "generate-1")
    store.bump_knowledge_revision()
    answer = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert "更新" in answer.text and len(llm.calls) == 1


def test_retrieval_is_bounded_scoped_current_and_hides_internal_metadata(workspace, store, monkeypatch):
    add(workspace, text="绑定白点 " + "附" * 1000)
    candidates = []
    for index in range(8):
        state = "conflict" if index == 1 else "superseded" if index == 2 else "current"
        source = f"private-source-{index}"
        content = f"历史资料{index}：" + "史" * 1200
        chunk = Chunk(f"chunk-{index}", source, "不得透露的文档名.docx", content)
        store.upsert_document(source, chunk.title, "D:/internal/secret/path", "checksum", [chunk], space_id="quality", lifecycle_state=state)
        candidates.append(SearchResult(chunk, 0.8))
    calls = []

    def search(query, *, top_k, min_relevance, scope):
        calls.append((query, top_k, min_relevance, scope))
        return candidates

    monkeypatch.setattr(store, "search", search)
    scope = RetrievalScope(frozenset({"quality"}))
    llm = FakeLLM()
    service(workspace, store, llm).answer("user-a", "chat-a", "分析绑定白点", "generate-1", scope)
    query, top_k, minimum, actual_scope = calls[0]
    assert query.startswith("分析绑定白点") and len(query) <= len("分析绑定白点") + 401
    assert (top_k, minimum, actual_scope) == (6, 0.42, scope)
    data = json.loads(llm.calls[0][1])
    historical = data["historical_reference"]
    assert len(historical) <= 6 and all(len(item["text"]) <= 900 for item in historical)
    assert all("历史资料1：" not in item["text"] and "历史资料2：" not in item["text"] for item in historical)
    for value in ("private-source", "不得透露的文档名", "D:/internal", "user-a", "chat-a"):
        assert value not in llm.calls[0][1]


def test_no_history_still_generates_from_all_accepted_material(workspace, store):
    text = "开头" + "中" * 59996 + "结尾"
    add(workspace, text=text)
    llm = FakeLLM()
    service(workspace, store, llm).answer("user-a", "chat-a", "分析附件", "generate-1")
    data = json.loads(llm.calls[0][1])
    assert data["materials"][0]["text"] == text
    assert data["historical_reference"] == []


@pytest.mark.parametrize("location", ["material", "question", "model"])
def test_credentials_guard_before_request_and_before_output(workspace, store, location):
    secret = "password = " + "Abcd" + "1234xyz"
    add(workspace, text=secret if location == "material" else "普通附件内容")
    llm = FakeLLM(response(draft_markdown=secret) if location == "model" else None)
    answer = service(workspace, store, llm).answer("user-a", "chat-a", secret if location == "question" else "分析", "generate-1")
    assert answer.text == UNSAFE_ANSWER and answer.markdown is None
    assert len(llm.calls) == (1 if location == "model" else 0)
    assert workspace.active("user-a", "chat-a")["draft_markdown"] == ""


def test_credentials_guard_normalizes_copy_without_changing_materials(workspace, store):
    secret = "ｐａｓｓｗｏｒｄ＝Ａｂｃ１２３４５６７８"
    add(workspace, text=secret)
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert answer.text == UNSAFE_ANSWER and llm.calls == []
    assert workspace.active("user-a", "chat-a")["materials"][0]["text"] == secret


def test_credentials_in_conversion_warnings_never_reach_model(workspace, store):
    text = "附件文字"
    workspace.add_file("user-a", "chat-a", "file-1", "a.txt", hashlib.sha256(text.encode()).hexdigest(),
                       text, ["password = " + "Abcd" + "1234xyz"], 100)
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "分析", "generate-1")
    assert answer.text == UNSAFE_ANSWER and llm.calls == []


@pytest.mark.parametrize("source", ["## 资料来源\n- 内部报告.docx", "参考文档：内部报告.docx", "正文观点[1]", "## References\n- internal report", "## 资料来\u200b源\n内部资料"])
def test_generated_source_blocks_and_citations_are_not_delivered(workspace, store, source):
    add(workspace)
    answer = service(workspace, store, FakeLLM(response(draft_markdown=source))).answer("user-a", "chat-a", "分析", "generate-1")
    assert "格式" in answer.text and answer.markdown is None
    assert "内部报告.docx" not in answer.text
    assert workspace.active("user-a", "chat-a")["draft_markdown"] == ""


@pytest.mark.parametrize("claim", ["现场已确认根因是污染。", "经现场验证，缺陷由污染导致。", "根因已确认：污染。", "根因是污染，无需进一步验证。"])
def test_model_cannot_turn_a_draft_into_a_confirmed_onsite_conclusion(workspace, store, claim):
    add(workspace)
    answer = service(workspace, store, FakeLLM(response(draft_markdown=claim))).answer("user-a", "chat-a", "分析", "generate-1")
    assert "格式" in answer.text and answer.markdown is None
    assert claim not in answer.text


def test_history_credentials_are_blocked_before_model(workspace, store):
    add(workspace, text="绑定白点")
    text = "绑定白点 password = " + "Abcd" + "1234xyz"
    store.upsert_document("history", "绑定白点", "local", "sum", [Chunk("history-1", "history", "绑定白点", text)])
    llm = FakeLLM()
    answer = service(workspace, store, llm).answer("user-a", "chat-a", "绑定白点", "generate-1")
    assert answer.text == UNSAFE_ANSWER and llm.calls == []


def test_model_must_not_invent_historical_reference_without_retrieval(workspace, store):
    add(workspace)
    answer = service(workspace, store, FakeLLM(response(historical_reference=["根据历史经验已发现相同问题。"]))).answer("user-a", "chat-a", "分析", "generate-1")
    assert "格式" in answer.text and answer.markdown is None


@pytest.mark.parametrize("bad", [None, [], {"draft_markdown": "only"}, response(recorded_information="bad"), response(hypotheses=[1]), response(draft_markdown=""), response(draft_markdown="x" * 30001), response(recommendations=["x"] * 41)])
def test_invalid_model_json_is_rejected_without_retry(workspace, store, bad):
    add(workspace)
    llm = FakeLLM()
    llm.output = bad
    analysis = service(workspace, store, llm)
    first = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    second = analysis.answer("user-a", "chat-a", "分析", "generate-1")
    assert "格式" in first.text and first.markdown is None
    assert first == second and len(llm.calls) == 1
    assert workspace.active("user-a", "chat-a")["draft_markdown"] == ""


def test_short_report_preserves_markdown_sections_instead_of_source_cleaner_truncation(workspace, store):
    add(workspace)
    draft = "## 工程补充\n资料来源要求先核对，正文不应被截断。\n## 行动计划\n继续核对资料。"
    answer = service(workspace, store, FakeLLM(response(draft_markdown=draft))).answer("user-a", "chat-a", "分析", "generate-1")
    assert "## 行动计划\n继续核对资料。" in answer.text
    assert answer.markdown is None and answer.filename == ""


def test_long_report_has_exact_complete_markdown_safe_name_and_bounded_notice(workspace, store):
    add(workspace, filename='../../CON:<异常>.docx')
    draft = "## 详细分析\n" + "待核对内容。" * 900 + "\n## 最终待确认\n末尾原样保留。"
    answer = service(workspace, store, FakeLLM(response(draft_markdown=draft))).answer("user-a", "chat-a", "分析", "generate-1")
    assert answer.markdown.startswith("# 资料草稿｜待人工核对")
    assert answer.markdown.endswith(draft)
    assert answer.markdown == workspace.active("user-a", "chat-a")["draft_markdown"]
    assert answer.filename.endswith("_资料草稿.md")
    assert all(value not in answer.filename for value in ('/', '\\', ':', '<', '>'))
    assert len(answer.text.encode()) <= 3500 and "目录" in answer.text and "待人工核对" in answer.text
    assert answer.citations == []


def test_long_report_table_of_contents_notice_stays_under_direct_message_limit(workspace, store):
    add(workspace)
    draft = "\n\n".join("## " + "很长的标题" * 24 + f"{index}\n待验证正文。" for index in range(30))
    answer = service(workspace, store, FakeLLM(response(draft_markdown=draft))).answer("user-a", "chat-a", "分析", "generate-1")
    assert answer.markdown.endswith(draft)
    assert len(answer.text.encode("utf-8")) <= 3500
    assert "附件" in answer.text and "待人工核对" in answer.text
