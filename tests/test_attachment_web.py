import json
from io import BytesIO
from unittest.mock import patch

import pytest
from docx import Document
from pptx import Presentation

from feishu_rag.attachment_parse import ParsedAttachment, parse_inline
from feishu_rag.attachment_tasks import AttachmentWorkspace
from feishu_rag.models import Chunk, RetrievalScope
from feishu_rag.rag import RagAnswer, RagService
from feishu_rag.store import IndexStore, PreparedDocument
from feishu_rag.web import handle_event


class LLM:
    def __init__(self):
        self.calls = 0

    def complete_json(self, *args, **kwargs):
        self.calls += 1
        return {
            "recorded_information": ["附件记录了待复测异常。"],
            "historical_reference": [], "hypotheses": ["可能与清洁有关，需验证。"],
            "recommendations": ["建议复测。"], "missing_information": ["缺少条件。"],
            "draft_markdown": "## 分析草稿\n建议补充检验条件。",
        }


class Feishu:
    def __init__(self):
        self.downloads, self.replies, self.files = [], [], []
        self.on_download = None
        self.on_upload = None

    def download_message_resource(self, message, key, resource_type="file"):
        self.downloads.append((message, key, resource_type))
        if self.on_download:
            self.on_download()
        return "附件记录了待复测异常。".encode()

    def reply_text(self, message, text):
        self.replies.append((message, text))

    def upload_markdown(self, filename, markdown):
        self.files.append((filename, markdown))
        if self.on_upload:
            self.on_upload()
        return "file-output"

    def upload_docx(self, filename, content):
        self.files.append((filename, content))
        if self.on_upload:
            self.on_upload()
        return "file-output"

    def reply_file(self, message, key):
        self.replies.append((message, key))


def event(message, kind="text", text="生成分析资料", *, owner="user-a", chat="chat-a", filename="材料.txt"):
    content = {"text": text} if kind == "text" else (
        {"image_key": "image-key"} if kind == "image" else {"file_name": filename, "file_key": "file-key"}
    )
    return {"header": {"event_type": "im.message.receive_v1"}, "event": {
        "sender": {"sender_type": "user", "sender_id": {"open_id": owner}},
        "message": {"message_id": message, "chat_id": chat, "message_type": kind,
                    "content": json.dumps(content, ensure_ascii=False)},
    }}


@pytest.fixture
def app(tmp_path):
    store = IndexStore(tmp_path / "rag.sqlite3")
    llm, feishu = LLM(), Feishu()
    rag = RagService(store, llm)
    yield store, llm, feishu, rag
    store.close()


def send(app, payload):
    return handle_event(payload, app[3], app[2], "verify")


def _trial_quality_sources(app):
    data = (
        ("plan", "HBW-PZ-LCM-WI-901 A1 HJR731024D 控制计划", "| 6 | 偏光片贴附 | - | - | - | 1 | 贴附精度 | - | 精度尺寸 | - | 参照731024D图纸 | 首件6pcs |\n| 7 | COG邦定 | - | - | - | 1 | 绑定精度 | - | 精度尺寸 | - | X≤4um，Y≤4um | 首检 |"),
        ("otp", "HBW-GC-LCM-SOP-902 731024D LCM段OTP烧录作业指导书A0", "## OTP\n| 步骤1 | 步骤2 |\n| 佩戴静电手环 | 确认治具程序 |\n| 7、注意事项\\n7.2.不可断电 | 8、点检项目/记录/文件\\n《治具点检记录表》 | 9.异常反馈\\n烧录异常反馈组长 |"),
        ("lcd", "HBW-PZ-LCM-SOP-903 LCD大板来料检验指引", "## 检验\n9.异常反馈\n9.1检验员发现异常及时反馈组长确认。"),
        ("outer", "HBW-PZ-LCM-SIP-904 LB LCM段外观检验 SIP", "联宝通用外观标准。"),
        ("electrical", "HBW-PZ-LCM-SIP-905 LB 通用型号LCM电测 SIP", "联宝通用电测标准。"),
        ("test", "HBW-GC-LCM-SOP-906 731024D LCM段电测作业指导书.md",
         "## 电测\n| 步骤1 | 步骤2 |\n| 检查治具接地 | 确认测试画面 |\n"
         "| 7、注意事项\\n先关闭测试开关再取下产品 | 9.异常反馈\\n设备异常报工程人员 |\n"
         "## 其他工序\n| 步骤1 |\n| 不相关的其他工序步骤 |"),
        ("other", "HJR731025D 检验规格", "其他料号的尺寸：123 mm。"),
    )
    app[0].apply_document_snapshot([
        PreparedDocument(k, title, k, k, (Chunk(k, k, title, md),), markdown=md)
        for k, title, md in data
    ])


@pytest.mark.parametrize(("question", "expected"), [
    ("731024", "现行资料"),
    ("731024D", "现行资料"),
    ("731024D 的QCP", "绑定精度"),
    ("731024D CP", "绑定精度"),
    ("LB的SIP罗列给我", "通用型号LCM电测"),
    ("联宝型号的SIP罗列给我", "LCM段外观检验"),
    ("731024D的SIP罗列给我", "未核实"),
    ("LCM-HJR731024D全套图纸", "受控图纸"),
    ("BOM多阶材料用量清单731024D", "BOM"),
    ("731024D LCDA尺寸", "规格"),
    ("731024D 贴附精度", "未核实数值"),
    ("731024D 绑定精度", "X≤4um"),
])
def test_quality_ppt_short_queries_use_title_and_do_not_guess(app, question, expected):
    _trial_quality_sources(app)
    send(app, event("quality-ppt-query", text=question))
    answer = app[2].replies[-1][1]
    assert expected in answer
    assert "123 mm" not in answer
    if "贴附精度" in question:
        assert "首件6pcs" not in answer
    assert app[1].calls == 0


def test_quality_trial_sip_followups_carry_scope_without_cross_chat(app):
    _trial_quality_sources(app)
    for i, question in enumerate(("731024D SIP", "电测", "缺陷判定", "不能都给？", "点缺陷", "IR孔", "透过率")):
        send(app, event(f"sip-chain-{i}", text=question))
        assert "731024" in app[2].replies[-1][1]
    assert "透过率" in app[2].replies[-1][1] and "未核实" in app[2].replies[-1][1]
    assert app[0].quality_context("user-a", "chat-b") == ()
    assert app[0].quality_context("user-b", "chat-a") == ()
    assert "731024" not in app[3].answer("透过率").text
    assert app[1].calls == 0


@pytest.mark.parametrize("question", [
    "电测", "那有关731024D LCM段电测的资料呢？",
])
def test_quality_electrical_query_answers_from_same_model_sop(app, question):
    _trial_quality_sources(app)
    send(app, event("electric-sip", text="731024D SIP"))
    send(app, event("electric-detail", text=question))
    answer = app[2].replies[-1][1]
    assert all(w in answer for w in ("731024D", "检查治具接地", "确认测试画面", "不能代替 SIP"))
    assert "不相关的其他工序步骤" not in answer
    assert "联宝通用电测标准" not in answer
    send(app, event("electric-later-sip", text="透过率"))
    assert "731024" in app[2].replies[-1][1] and "未核实" in app[2].replies[-1][1]
    assert app[1].calls == 0


def test_quality_electrical_sop_never_returns_another_models_steps(app):
    _trial_quality_sources(app)
    answer = app[3].answer("731025D 电测")
    assert answer.status == "missing"
    assert "731025" in answer.text and "电测作业指导书" in answer.text
    assert "检查治具接地" not in answer.text


@pytest.mark.parametrize(("previous", "question", "expected", "excluded"), [
    (True, "作业步骤", "确认治具程序", "治具点检记录表"),
    (True, "注意事项", "不可断电", "确认治具程序"),
    (False, "OTP烧录的作业步骤", "确认治具程序", "治具点检记录表"),
    (False, "OTP烧录的注意事项", "不可断电", "确认治具程序"),
])
def test_quality_otp_details_keep_selected_work_instruction(app, previous, question, expected, excluded):
    _trial_quality_sources(app)
    if previous:
        send(app, event("otp-context", text="OTP烧录"))
    send(app, event("otp-detail", text=question))
    answer = app[2].replies[-1][1]
    assert expected in answer
    assert excluded not in answer
    assert app[1].calls == 0


def test_quality_incoming_inspection_gives_a_catalog_without_prior_context(app):
    _trial_quality_sources(app)
    send(app, event("incoming-catalog", text="来料检验"))
    answer = app[2].replies[-1][1]
    assert "现行来料检验资料" in answer and "LCD大板来料检验指引" in answer
    assert app[1].calls == 0


def test_quality_context_expires_and_document_scope_is_not_widened(app):
    _trial_quality_sources(app)
    send(app, event("expired-sip-context", text="731024D SIP"))
    assert app[0].quality_context("user-a", "chat-a")
    with app[0].connection:
        app[0].connection.execute("UPDATE quality_query_context SET expires_at=0")
    assert app[0].quality_context("user-a", "chat-a") == ()
    restricted = RetrievalScope(allowed_space_ids=frozenset({"not-allowed"}))
    assert app[3].answer("731024D QCP", restricted).status == "missing"
    assert app[3].answer("联宝型号的SIP罗列给我", restricted).status == "missing"


def test_quality_trial_otp_gives_four_sections_and_lcd_chain_stops_loop(app):
    _trial_quality_sources(app)
    send(app, event("otp-all", text="OTP烧录"))
    assert all(w in app[2].replies[-1][1] for w in (
        "作业步骤", "注意事项", "点检记录", "异常反馈", "不可断电", "治具点检记录表",
    ))
    for i, question in enumerate(("SOP", "LCD大板", "异常反馈", "来料检验", "LCD大板")):
        send(app, event(f"lcd-chain-{i}", text=question))
        answer = app[2].replies[-1][1]
        if question == "异常反馈":
            assert "及时反馈组长" in answer and "## 检验" not in answer
        elif question != "SOP":
            assert "## 检验" in answer
    assert app[1].calls == 0


def _seed_named_control_plan_and_unrelated_attachment(app, second_text=None):
    store = app[0]
    title = "HBW-PZ-LCM-WI-901 A1 HJR731024D 控制计划.md"
    text = "# 控制计划\n\n同料号现行控制计划核验标记。"
    store.apply_document_snapshot([
        PreparedDocument(key, title, key, key, (Chunk(key, key, title, body),), markdown=body)
        for key, body in (("plan-one", text), ("plan-two", text if second_text is None else second_text))
    ])
    workspace = AttachmentWorkspace(store)
    task = workspace.add_file("user-a", "chat-a", "previous-file", "合成其他型号报告.txt",
                              "a"*64, "无关附件的私有记录。", (), 40)
    return workspace, task


@pytest.mark.parametrize("question", [
    "HJR731024D 控制计划",
    "帮我找一下 731024 的控制计划",
    "请把《HBW-PZ-LCM-WI-901 A1 HJR731024D 控制计划》的完整内容发给我",
])
def test_named_document_bypasses_active_attachment_and_opens_identical_copy(app, question):
    workspace, before = _seed_named_control_plan_and_unrelated_attachment(app)
    send(app, event("plain-document-lookup", text=question))
    assert "同料号现行控制计划核验标记" in app[2].replies[-1][1]
    assert "无关附件" not in app[2].replies[-1][1]
    assert workspace.active("user-a", "chat-a") == before
    assert app[1].calls == 0


def test_conflicting_same_named_control_plans_are_not_arbitrarily_opened(app):
    workspace, before = _seed_named_control_plan_and_unrelated_attachment(app, "不同的控制标准。")
    send(app, event("conflicting-plans", text="HJR731024D 控制计划"))
    assert "同名资料内容不同" in app[2].replies[-1][1]
    assert "不同的控制标准" not in app[2].replies[-1][1]
    assert workspace.active("user-a", "chat-a") == before
    assert app[1].calls == 0


def test_broad_model_catalog_and_then_explicit_attachment_review_keep_separate(app):
    workspace, before = _seed_named_control_plan_and_unrelated_attachment(app)
    send(app, event("which-model-docs", text="请你输出有关731024型号的资料"))
    assert "共 1 份" in app[2].replies[-1][1] and "控制计划" in app[2].replies[-1][1]
    assert workspace.active("user-a", "chat-a") == before
    assert app[1].calls == 0
    send(app, event("review-current-upload", text="帮我审核刚上传的报告"))
    assert app[1].calls == 1


@pytest.mark.parametrize("outcome", ["success", "parse_error", "cleared"])
def test_ppt_review_waits_then_replies_to_original_question(app, outcome):
    store, llm, feishu, _ = app
    upload = event("ppt-upload", kind="file", filename="合成演示报告.pptx")
    review = event("ppt-review", text="帮我识别报告哪里存在问题")

    def while_downloading():
        send(app, review)
        assert llm.calls == 0
        if outcome == "cleared":
            send(app, event("ppt-clear", text="清空附件"))

    feishu.on_download = while_downloading
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("合成异常报告。", ()),
               side_effect=ValueError("附件没有可用文本") if outcome == "parse_error" else None):
        send(app, upload)
    replies = [t for m, t in feishu.replies if m == "ppt-review"]
    assert "正在处理" in replies[0] and "自动" in replies[0]
    if outcome == "success":
        assert len(replies) == 2 and "待复测异常" in replies[1] and llm.calls == 1
        assert [m for m, _ in feishu.replies] == ["ppt-review", "ppt-upload", "ppt-review"]
        assert send(app, review) == {"status": "duplicate"}
        assert llm.calls == 1
    elif outcome == "parse_error":
        assert len(replies) == 2 and "未能完成" in replies[1] and llm.calls == 0
    else:
        assert len(replies) == 1 and llm.calls == 0
    assert store.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_deferred_ppt_review_claims_once_after_notice_even_if_upload_finishes_first(app):
    store = app[0]
    ws = AttachmentWorkspace(store)
    task = ws.begin_upload("user-a", "chat-a", ppt_upload_id="upload-a")
    assert ws.defer_ppt_review("user-b", "chat-a", "other-user", "审核报告") is None
    assert ws.defer_ppt_review("user-a", "chat-b", "other-chat", "审核报告") is None
    assert ws.defer_ppt_review("user-a", "chat-a", "review-a", "帮我识别报告哪里存在问题") == "queued"
    assert ws.defer_ppt_review("user-a", "chat-a", "review-b", "审核报告") == "occupied"
    assert ws.advance_ppt_review("user-a", "chat-a", upload_id="upload-a", revision=2) is None
    claimed = ws.advance_ppt_review("user-a", "chat-a", review_id="review-a")
    assert (claimed["task_id"], claimed["ready_revision"], claimed["review_id"]) == (task["id"], 2, "review-a")
    assert ws.advance_ppt_review("user-a", "chat-a", review_id="review-a") is None


REPORT_HELP_CASE = "你会不会写报告，有没有这个功能，如果没有，你的功能是什么"
# Keep the screenshot's sentence structure without putting the real incident into Git.
REPORT_CASE = "DEMO-025出现异响2PCS，不良为终检测试出现，不良率2.5%，需生成8D报告"


def report_doc(feishu):
    assert len(feishu.files) == 1 and feishu.files[0][0].endswith(".docx")
    return Document(BytesIO(feishu.files[0][1]))


def report_text(doc):
    return "\n".join([p.text for p in doc.paragraphs] + [
        "：".join(cell.text for cell in row.cells) for table in doc.tables for row in table.rows
    ])


@pytest.mark.parametrize("question", [REPORT_HELP_CASE, "你能写8D报告吗？", "有没有写报告的功能？"])
def test_report_capability_explains_text_draft_without_upload(app, question):
    assert send(app, event("report-help", text=question)) == {"status": "ok"}
    answer = app[2].replies[-1][1]
    assert "8D" in answer and "无需上传附件" in answer
    assert "暂无依据" not in answer and "D1 团队" not in answer
    assert app[1].calls == 0


def test_text_delivers_complete_8d_word_report_without_asking_for_upload(app):
    store, llm, feishu, _ = app
    before = store.knowledge_revision()
    payload = event("typed-8d", text=REPORT_CASE)
    assert send(app, payload) == {"status": "ok"}
    doc = report_doc(feishu)
    answer = report_text(doc)
    assert "待人工核对" in answer
    assert [p.text[:2] for p in doc.paragraphs if p.style.name == "Heading 1" and p.text.startswith("D")] == [f"D{i}" for i in range(9)]
    assert len(doc.tables) >= 5
    assert "复测" in answer and "在制品" in answer and "签核" in answer
    for raw in ("DEMO-025", "异响2PCS", "终检测试", "不良率2.5%"):
        assert raw in answer
    for pending in ("发生时间：待补充", "批次：待补充", "检验总数：待补充", "根因：待验证", "验证结果：待补充"):
        assert pending in answer
    assert "80件" not in answer and "确认根因" not in answer and "需生成8D报告" not in answer
    assert store.knowledge_revision() == before
    assert store.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    assert AttachmentWorkspace(store).active("user-a", "chat-a") is None
    assert feishu.downloads == [] and llm.calls == 0
    assert feishu.replies[0] == ("typed-8d", "file-output")
    assert "Word" in feishu.replies[-1][1] and "D1 团队" not in feishu.replies[-1][1]
    assert send(app, payload) == {"status": "duplicate"}
    assert len(feishu.replies) == 2 and len(feishu.files) == 1


def test_text_report_can_start_with_request_and_keep_explicit_fields(app):
    send(app, event("typed-fields", text="请生成一份8D报告：批次：A-01；检验总数：50件；发现黑屏2件"))
    answer = report_text(report_doc(app[2]))
    assert "批次：A-01" in answer and "检验总数：50件" in answer
    assert "发现黑屏2件" in answer and "发生时间：待补充" in answer


def test_quality_search_prefers_exact_current_part_to_other_black_screen_case(app):
    store = app[0]
    fixtures = (
        ("same", "HJR731024D 控制计划", "线前电测检查画面和功能。", "current"),
        ("other", "731025 黑屏不良分析报告", "线前发现黑屏，执行黑屏判定和复测。", "current"),
        ("near", "1731024 黑屏不良分析报告", "黑屏分析记录。", "current"),
        ("old", "731024 黑屏历史控制计划", "黑屏。", "superseded"),
    )
    store.apply_document_snapshot([
        PreparedDocument(key, title, key, key, (Chunk(key, key, title, body),),
                         lifecycle_state=state)
        for key, title, body, state in fixtures
    ])
    hits = store.search("731024 黑屏", top_k=4)
    assert hits[0].chunk.source_id == "same"
    assert all(item.chunk.source_id != "old" for item in hits)


@pytest.mark.parametrize("command", ("请生成完整Word版8D报告", "请生成完整的8D Word报告", "需生成8D报告"))
def test_text_eight_d_word_includes_same_part_not_other_part_case(app, command):
    store = app[0]
    fixtures = (
        ("same", "HJR731024D 控制计划", "线前电测检查画面和功能。"),
        ("other", "731025 黑屏不良分析报告", "8D报告记录黑屏根因和执行结果。"),
    )
    store.apply_document_snapshot([
        PreparedDocument(key, title, key, key, (Chunk(key, key, title, body),))
        for key, title, body in fixtures
    ])
    send(app, event("typed-part-8d", text=f"731024线前测试黑屏1PCS，不良率1%，{command}"))
    answer = report_text(report_doc(app[2]))
    assert "HJR731024D 控制计划" in answer
    assert "731025 黑屏不良分析报告" not in answer
    assert "根因：待验证" in answer and "100PCS" not in answer


def test_automatic_8d_keeps_safe_title_without_copying_restricted_excerpt(app):
    store = app[0]
    title = "HJR731024D 控制计划"
    reference = "黑屏复测详见 https://example.invalid/内部资料"
    store.apply_document_snapshot([
        PreparedDocument("same", title, "same", "same", (Chunk("same", "same", title, reference),))
    ])
    send(app, event("typed-8d-restricted", text="731024线前黑屏，需生成8D报告"))
    answer = report_text(report_doc(app[2]))
    assert title in answer
    assert "example.invalid" not in answer
    assert app[1].calls == 0


def test_explicit_request_for_detailed_8d_with_spacing_returns_word(app):
    send(app, event("typed-detailed", text="演示样件黑屏1PCS，帮我生成一份详细的 Word 版 8D 报告"))
    assert "演示样件黑屏1PCS" in report_text(report_doc(app[2]))
    assert app[1].calls == 0


def test_8d_report_keeps_unconfirmed_conditions_in_user_records(app):
    send(app, event("unconfirmed-fact", text="终检黑屏2件，生成一份完整的Word版8D报告：是否同批次复现尚未确认"))
    assert "是否同批次复现尚未确认" in report_text(report_doc(app[2]))
    assert app[1].calls == 0


def test_text_report_does_not_truncate_thousands_separators(app):
    send(app, event("typed-thousands", text="发现异响2台；检验总数：1,200台；生成8D报告"))
    answer = report_text(report_doc(app[2]))
    assert "检验总数：1,200台" in answer
    assert "检验总数：1" not in answer.splitlines()


@pytest.mark.parametrize("question", ["生成8D报告", "生成8D报告，谢谢"])
def test_8d_command_alone_asks_for_anomaly_instead_of_empty_draft(app, question):
    send(app, event("empty-8d", text=question))
    answer = app[2].replies[-1][1]
    assert "请输入异常情况" in answer and "无需上传附件" in answer
    assert "D1 团队" not in answer and app[1].calls == 0


@pytest.mark.parametrize("question", [
    "怎么写8D报告？", "8D报告的模板在哪里？", "不要生成8D报告", "8D报告是否需要写？",
    "8D报告怎么写，能给我举例吗？", "请问生成8D报告的流程是什么？", "请完整输出《8D报告》",
    "帮我修改这份8D报告", "只想查8D报告的流程，不需要生成8D报告",
    "制度写着：生成8D报告；这个要求是什么意思？", "制度写着，生成8D报告；这个要求是什么意思？",
])
def test_8d_queries_and_negated_requests_do_not_generate(app, question):
    send(app, event("knowledge-8d", text=question))
    answer = app[2].replies[-1][1]
    assert "8D 报告草稿｜待人工核对" not in answer and "请输入异常情况" not in answer


@pytest.mark.parametrize("prefix", [
    "", "不要用这些附件，", "无需使用本次附件，", "不要用我上传的附件，", "不要参考刚才上传的附件，",
])
def test_text_report_ignores_and_preserves_unrelated_active_attachment(app, prefix):
    store, llm, feishu, _ = app
    workspace = AttachmentWorkspace(store)
    before = workspace.add_file("user-a", "chat-a", "prior-upload", "旧资料.txt", "a" * 64, "不相关的旧附件", (), 21)
    send(app, event("typed-isolated", text=prefix + REPORT_CASE))
    answer = report_text(report_doc(feishu))
    assert "异响2PCS" in answer and "不相关的旧附件" not in answer
    assert workspace.active("user-a", "chat-a")["revision"] == before["revision"]
    assert llm.calls == 0


def test_8d_capability_question_followed_by_explicit_request_uses_facts(app):
    send(app, event("help-and-draft", text="你能写8D报告吗？终检黑屏2件，生成8D报告"))
    reply = report_text(report_doc(app[2]))
    assert "待人工核对" in reply and "终检黑屏2件" in reply
    assert "你能写8D报告吗" not in reply
    assert app[1].calls == 0


def test_report_generated_from_explicit_current_attachment_returns_word(app):
    store, llm, feishu, _ = app
    AttachmentWorkspace(store).add_file("user-a", "chat-a", "prior-upload", "材料.txt", "a" * 64, "附件记录了待复测异常。", (), 36)
    send(app, event("attachment-8d", text="根据本次附件生成8D报告"))
    assert "附件记录了待复测异常" in report_text(report_doc(feishu))
    assert llm.calls == 0 and "待人工核对" in feishu.replies[-1][1]


def test_8d_draft_does_not_echo_mentions_or_credentials(app):
    send(app, event("mention-8d", text='黑屏1件 <at user_id="all">所有人</at>，需生成8D报告'))
    assert "<at" not in app[2].replies[-1][1]
    assert "<at" not in report_text(report_doc(app[2]))
    secret = "D3m0" + "Only234"
    send(app, event("secret-8d", text=f"黑屏1件，密码={secret}，需生成8D报告"))
    assert secret not in app[2].replies[-1][1]
    assert "8D 报告草稿" not in app[2].replies[-1][1]
    assert len(app[2].files) == 1


def test_8d_draft_blocks_credential_with_invisible_separator(app):
    label = "密" + chr(0x200B) + "码"
    secret = "D3m0" + "Only234"
    send(app, event("hidden-secret-8d", text=f"黑屏1件，{label}={secret}，生成8D报告"))
    assert secret not in app[2].replies[-1][1]
    assert "8D 报告草稿" not in app[2].replies[-1][1]
    assert app[2].files == []


def policy(store, *, space="quality", state="current"):
    title = "品质异常处理培训"
    text = "品质异常处理培训规定：先记录异常，再隔离同批次并通知品质部门；复核完成后才可放行。"
    store.apply_document_snapshot([PreparedDocument(space, title, "policy.txt", "1",
        (Chunk(space + "-chunk", space, title, text),), space_id=space, document_version="A1", lifecycle_state=state)])


KB_REQUEST = "根据知识库资料，生成一份完整的品质异常处理培训报告"


def chapter_response(system, user, **kwargs):
    payload = json.loads(user)
    assert kwargs["purpose"] == "document_report"
    rows = payload["evidence"]
    assert rows
    quoted = next(line for line in reversed(rows[0]["text"].splitlines()) if line.strip())
    return {"sections": {
        name: {"paragraphs": [
            "资料摘录：" + quoted,
            "建议：保留异常登记、隔离台账和复核记录，按现行流程交由对应岗位核对，发现缺项先登记再补充。",
        ], "references": [rows[0]["id"]]} for name in payload["chapters"]
    }}


def test_explicit_new_knowledge_report_delivers_expanded_word_sections(app):
    store, llm, feishu, _ = app
    policy(store)
    before = store.knowledge_revision()
    with patch.object(llm, "complete_json", side_effect=chapter_response) as model:
        send(app, event("kb-report", text=KB_REQUEST))
    doc = report_doc(feishu)
    headings = [p.text for p in doc.paragraphs if p.style.name == "Heading 1"]
    assert all(x in headings for x in ("摘要与适用范围", "资料依据与现状", "分析与风险", "建议与实施计划", "验证与复核", "待补充事项"))
    assert "A1" in report_text(doc) and "复核完成后才可放行" in report_text(doc)
    assert "Word" in feishu.replies[-1][1] and "复核完成后才可放行" not in feishu.replies[-1][1]
    assert store.knowledge_revision() == before and 2 == model.call_count


def test_knowledge_report_does_not_read_out_of_scope_or_old_version(app):
    store, llm, _, rag = app
    policy(store, space="private")
    policy(store, space="allowed", state="superseded")
    answer = rag.answer(KB_REQUEST, RetrievalScope(frozenset({"allowed"})))
    assert answer.status in {"missing", "insufficient"}
    assert "未生成完整报告" in answer.text and llm.calls == 0
    assert not getattr(answer, "docx", None)


@pytest.mark.parametrize("reason", ["sections", "bogus_ref", "invented_quote"])
def test_incomplete_or_untraceable_knowledge_report_does_not_send_partial_word(app, reason):
    policy(app[0])
    def invalid(system, user, **kwargs):
        result = chapter_response(system, user, **kwargs)
        if reason == "sections":
            result["sections"].pop(next(iter(result["sections"])))
        elif reason == "bogus_ref":
            next(iter(result["sections"].values()))["references"] = ["unlisted-99"]
        else:
            next(iter(result["sections"].values()))["paragraphs"][0] = "资料摘录：已对该生产线抽检一百批次，并且所有验证结果均为合格。"
        return result
    with patch.object(app[1], "complete_json", side_effect=invalid):
        send(app, event("incomplete-report", text=KB_REQUEST))
    assert not app[2].files and "未生成完整报告" in app[2].replies[-1][1]


def test_knowledge_report_not_sent_if_version_changes_during_upload(app):
    store, llm, feishu, _ = app
    policy(store)
    feishu.on_upload = lambda: policy(store, space="new")
    with patch.object(llm, "complete_json", side_effect=chapter_response):
        send(app, event("stale-report", text=KB_REQUEST))
    assert len(feishu.files) == 1 and len(feishu.replies) == 1
    assert "资料正在更新" in feishu.replies[-1][1]


def test_attachment_report_cannot_use_other_users_materials(app):
    workspace = AttachmentWorkspace(app[0])
    workspace.add_file("user-a", "chat-a", "original", "资料.txt", "a" * 64, "不可跨用户使用", (), 18)
    send(app, event("other-user", owner="user-b", text="根据本次附件生成8D报告"))
    assert not app[2].files and "请先在当前聊天上传材料" in app[2].replies[-1][1]


def test_attachment_report_not_sent_if_attachments_cleared_during_upload(app):
    workspace = AttachmentWorkspace(app[0])
    workspace.add_file("user-a", "chat-a", "original", "资料.txt", "a" * 64, "已记录复测异常", (), 18)
    app[2].on_upload = lambda: workspace.clear("user-a", "chat-a")
    send(app, event("cleared-draft", text="根据本次附件生成8D报告"))
    assert len(app[2].files) == 1 and len(app[2].replies) == 1
    assert "资料正在更新" in app[2].replies[-1][1]


def test_attachment_word_delivery_finishes_task_before_next_upload(app):
    workspace = AttachmentWorkspace(app[0])
    previous = workspace.add_file("user-a", "chat-a", "original", "old.txt", "a" * 64, "旧案材料记录", (), 18)
    send(app, event("word-report", text="根据本次附件生成8D报告"))
    assert "旧案材料记录" in report_text(report_doc(app[2]))
    assert workspace.active("user-a", "chat-a")["state"] == "answered"
    next_upload = workspace.begin_upload("user-a", "chat-a")
    assert next_upload["id"] != previous["id"] and next_upload["materials"] == []


def test_word_upload_failure_does_not_claim_complete_delivery(app):
    from feishu_rag.feishu_client import FeishuAPIError

    with patch.object(app[2], "upload_docx", side_effect=FeishuAPIError("upload unavailable")):
        send(app, event("failed-upload", text=REPORT_CASE))
    assert len(app[2].replies) == 1 and "未完成交付" in app[2].replies[-1][1]
    assert "D8" not in app[2].replies[-1][1]


def test_named_source_must_exist_and_have_complete_prepared_text(app):
    policy(app[0])
    send(app, event("no-prepared-body", text="根据《品质异常处理培训》生成一份品质异常培训报告"))
    assert not app[2].files and "指定资料未唯一匹配" in app[2].replies[-1][1]
    assert app[1].calls == 0


def test_named_source_report_uses_prepared_text_not_double_interpreted_as_fulltext(app):
    store, llm, feishu, _ = app
    store.apply_document_snapshot([PreparedDocument("named", "演示复核办法", "draft.txt", "revision-one",
        (Chunk("named-content", "named", "演示复核办法", "普通索引摘要"),),
        document_version="B2", markdown="# 演示复核办法\n复核完成后才可放行。")])
    def model(system, user, **kwargs):
        evidence = json.loads(user)["evidence"]
        assert "复核完成后才可放行" in evidence[0]["text"] and "普通索引摘要" not in evidence[0]["text"]
        return chapter_response(system, user, **kwargs)
    with patch.object(llm, "complete_json", side_effect=model):
        send(app, event("named-current", text="根据《演示复核办法》生成一份完整的复核报告"))
    assert "演示复核办法｜版本 B2" in report_text(report_doc(feishu))


def test_file_ack_then_prompt_generates_once_without_indexing(app):
    store, llm, feishu, rag = app
    before = store.knowledge_revision()
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("附件记录了待复测异常。")):
        assert send(app, event("file-1", "file")) == {"status": "ok"}
    assert llm.calls == 0
    assert "1" in feishu.replies[-1][1] and "不" in feishu.replies[-1][1]
    assert send(app, event("prompt-1")) == {"status": "ok"}
    assert llm.calls == 1
    assert "待人工核对" in feishu.replies[-1][1]
    assert send(app, event("prompt-1")) == {"status": "duplicate"}
    assert llm.calls == 1
    assert store.knowledge_revision() == before
    assert store.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def test_dwg_and_legacy_rejected_without_download(app):
    for i, name in enumerate(("图纸.dwg", "旧资料.doc", "程序.exe")):
        assert send(app, event(f"bad-{i}", "file", filename=name)) == {"status": "ok"}
    assert app[2].downloads == []
    assert app[1].calls == 0
    assert AttachmentWorkspace(app[0]).active("user-a", "chat-a") is None


def test_other_actor_or_chat_cannot_analyze_private_attachment(app):
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("私有材料")):
        send(app, event("file-1", "file"))
    with patch.object(app[3], "answer", return_value=RagAnswer("普通知识库回复", [])) as normal:
        send(app, event("other-1", owner="user-b"))
        send(app, event("other-2", chat="chat-b"))
    assert normal.call_count == 2
    assert app[1].calls == 0


def test_clear_during_parse_does_not_resurrect_upload(app):
    def parse(*args):
        send(app, event("clear-1", text="清空附件"))
        return ParsedAttachment("过时附件")
    with patch("feishu_rag.web.parse_attachment", side_effect=parse):
        send(app, event("file-1", "file"))
    assert AttachmentWorkspace(app[0]).active("user-a", "chat-a") is None
    assert "清空" in app[2].replies[-1][1]
    assert app[1].calls == 0


def test_image_uses_message_resource_and_parser(app):
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("图片文字", ("仅OCR",))) as parser:
        send(app, event("image-1", "image"))
    assert app[2].downloads == [("image-1", "image-key", "image")]
    assert parser.call_args.args[0] == "图片.png"
    assert "OCR" in app[2].replies[-1][1]


def test_attachment_requires_trusted_actor_and_chat(app):
    payload = event("file-1", "file", owner="", chat="")
    send(app, payload)
    assert app[2].downloads == []
    assert "身份" in app[2].replies[-1][1]


def test_duplicate_file_event_never_redownloads(app):
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("材料")):
        send(app, event("file-1", "file"))
        assert send(app, event("file-1", "file")) == {"status": "duplicate"}
    assert len(app[2].downloads) == 1


def test_help_does_not_invoke_model(app):
    send(app, event("help-1", text="附件怎么用"))
    assert app[1].calls == 0
    assert "24" in app[2].replies[-1][1] and "群" in app[2].replies[-1][1]


def test_policy_question_containing_attachment_stays_normal_rag(app):
    with patch.object(app[3], "answer", return_value=RagAnswer("需提供发票等材料", [])) as normal:
        send(app, event("policy-1", text="报销需要哪些附件？"))
    normal.assert_called_once_with("报销需要哪些附件？")
    assert app[1].calls == 0


def test_clear_is_not_blocked_by_exhausted_model_quota(app):
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("材料")):
        send(app, event("file-1", "file"))
    with patch.object(app[0], "claim_rate_limit", return_value=False) as quota:
        send(app, event("clear-1", text="清空附件"))
    assert AttachmentWorkspace(app[0]).active("user-a", "chat-a") is None
    assert "清空" in app[2].replies[-1][1]
    quota.assert_not_called()


def test_generated_attachment_text_cannot_trigger_feishu_mentions(app):
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("材料")):
        send(app, event("file-1", "file"))
    original = app[1].complete_json
    def generate(*args, **kwargs):
        response = original(*args, **kwargs)
        response["draft_markdown"] = '<at user_id="all">所有人</at> 这是文档内容，不应通知群成员。'
        return response
    with patch.object(app[1], "complete_json", side_effect=generate):
        send(app, event("prompt-1"))
    assert "<at" not in app[2].replies[-1][1].lower()
    assert "所有人" in app[2].replies[-1][1]


@pytest.mark.parametrize("kind", ["8D", "RCA", "FA"])
def test_quality_draft_with_partial_case_delivers_editable_word(app, kind):
    send(app, event("partial", text=f"生成一份 {kind} 报告初稿：终检发现2件黑屏；疑似接触不良；复测1件恢复"))
    doc = report_doc(app[2])
    body = report_text(doc)
    assert "【可能原因／待确认】：疑似接触不良" in body
    assert "材料记录：复测1件恢复" in body
    assert "【待补充】原有检验要求" in body
    assert "疑似接触不良" in body and app[1].calls == 0
    if kind == "FA":
        assert "失效样品与分析方法" in body


@pytest.mark.parametrize("kind", ["8D", "RCA", "FA"])
def test_quality_review_checks_all_fields_and_grounds_excerpts(app, kind):
    from feishu_rag.report_document import QUALITY_SECTIONS
    result = {key: {"quote": "", "finding": "未提供对应记录", "action": "补充原始记录"}
              for key in QUALITY_SECTIONS}
    result["效果验证"] = {"quote": "复测1件恢复", "finding": "只记录了单件复测", "action": "补本批次的验证记录"}
    with patch.object(app[1], "complete_json", return_value=result) as model:
        send(app, event("review", text=f"审核{kind}报告：复测1件恢复"))
    text = report_text(report_doc(app[2]))
    assert all(key in text for key in QUALITY_SECTIONS)
    assert "原文：复测1件恢复" in text and "补本批次的验证记录" in text
    assert model.call_args.kwargs["purpose"] == "document_report"
    result["效果验证"]["quote"] = "凭空添加的记录"
    with patch.object(app[1], "complete_json", return_value=result):
        send(app, event("bad-review", text=f"审核{kind}报告：复测1件恢复"))
    assert len(app[2].files) == 1 and "未匹配原文" in app[2].replies[-1][1]


def test_quality_review_uses_only_current_private_case(app):
    send(app, event("upload-review", "file"))
    send(app, event("other-chat-review", text="审核附件中的FA报告", chat="other"))
    assert app[1].calls == 0 and not app[2].files
    send(app, event("attachment-generation", text="根据本次附件生成RCA报告"))
    assert "附件记录了待复测异常" in report_text(report_doc(app[2]))


def test_quality_question_cites_grounded_source_version(app):
    app[0].apply_document_snapshot([PreparedDocument(
        "demo", "演示 PFMEA", "demo", "demo",
        (Chunk("demo", "demo", "演示 PFMEA", "检查定位销。", page=2),), document_version="A2")])
    response = {"status": "answerable", "answer": "检查定位销。", "clarifying_question": "",
                "evidence_quotes": ["检查定位销"]}
    with patch.object(app[1], "complete_json", return_value=response):
        send(app, event("cited", text="演示 PFMEA 如何检查定位销？"))
    assert "演示 PFMEA｜版本：A2｜第 2 页" in app[2].replies[-1][1]
    response["evidence_quotes"] = ["虚构原文"]
    with patch.object(app[1], "complete_json", return_value=response):
        send(app, event("ungrounded", text="演示 PFMEA 如何检查定位销？"))
    assert "【待确认】" in app[2].replies[-1][1]


def test_quality_partial_report_with_unavailable_requested_standard(app):
    send(app, event("missing-standard", text="根据《演示规格》生成FA报告：抽检发现黑屏"))
    body = report_text(report_doc(app[2]))
    assert "抽检发现黑屏" in body and "所请求的知识库依据未核实" in body


def test_quality_draft_keeps_confirmed_and_suspected_causes_separate(app):
    send(app, event("mixed-causes", text="生成RCA报告：工程师确认根因：治具磨损；疑似接触不良"))
    body = report_text(report_doc(app[2]))
    assert "工程师确认记录：工程师确认根因：治具磨损" in body
    assert "【可能原因／待确认】：疑似接触不良" in body


def test_quality_review_received_during_upload_replies_with_word_after_parse(app):
    from feishu_rag.report_document import QUALITY_SECTIONS
    reply = {key: {"quote": "", "finding": "尚待复核", "action": "补原始记录"} for key in QUALITY_SECTIONS}
    app[2].on_download = lambda: send(app, event("review-in-flight", text="审核附件中的8D报告"))
    with patch.object(app[1], "complete_json", return_value=reply) as model, patch(
            "feishu_rag.web.parse_attachment", return_value=ParsedAttachment("合成调查记录", ())):
        send(app, event("pptx-input", "file", filename="试验.pptx"))
    messages = [text for mid, text in app[2].replies if mid == "review-in-flight"]
    assert "正在处理" in messages[0] and "file-output" in messages
    assert "审核意见" in report_text(report_doc(app[2])) and model.call_count == 1

@pytest.mark.parametrize(("question", "name", "node"), [
    ("140025全套图纸", "LCM-HJR140025D 全套图纸(1).dwg", "dwgToken"),
    ("140025控制计划", "HBW-PZ-LCM-WI-046 A1 HJR140025D 控制计划(1).xlsx", "excelToken"),
    ("LCD_TUC_check_sheet_ V1.0---可靠性 调出附件", "LCD_TUC_check_sheet_ V1.0---可靠性.xlsx", "sheetToken"),
])
def test_quality_original_uses_wiki_permissions(app, question, name, node):
    app[0].apply_document_snapshot([PreparedDocument(
        f"feishu:quality:{node}", name, f"wiki/quality/{node}", "hash", (), "quality",
        parser_version="wiki-original-v1")])
    send(app, event("original", text=question))
    assert f"https://www.feishu.cn/wiki/{node}" in app[2].replies[-1][1]
    hidden = app[3].answer(question, RetrievalScope(frozenset({"other"})))
    assert node not in hidden.text and name not in hidden.text


def test_quality_initial_report_writes_provided_records_in_eight_d(app):
    send(app, event("initial", text="生成初版报告：型号：131003；不良现象：黑屏；不良比例：3：89；发生地点：客户端产线"))
    body = report_text(report_doc(app[2]))
    assert all(term in body for term in ("D2 问题描述", "131003", "黑屏", "3：89", "客户端产线", "比例两项各代表什么", "流出原因"))

@pytest.mark.parametrize("query", ["HBW-PZ-LCM-SOP-003 IQC作业指导书B0", "HBW-PZ-LCM-SOP-003"])
def test_named_sop_retrieved_during_attachment_task(app, query):
    store, llm, feishu, rag = app
    title = "HBW-PZ-LCM-SOP-003  IQC作业指导书B0.md"
    store.apply_document_snapshot([PreparedDocument("iqc", title, "iqc", "checksum",
        (Chunk("iqc", "iqc", title, "来料检验正文"),), space_id="quality", markdown="来料检验正文")])
    send(app, event("private", "file"))
    previous = AttachmentWorkspace(store).active("user-a", "chat-a")
    send(app, event("lookup", text=query))
    assert "来料检验正文" in feishu.replies[-1][1] and llm.calls == 0
    assert rag.answer_named_document(query, RetrievalScope(frozenset({"other"}))) is None
    assert AttachmentWorkspace(store).active("user-a", "chat-a")["revision"] == previous["revision"]

def test_m4_writes_eight_d_sections_with_inline_gaps(app):
    from feishu_rag.report_document import EIGHT_D_HEADINGS
    app[1].model = "MiniMax-M4"
    response = {f"D{i}": {"body": f"{title}正文", "missing": f"{title}记录"} for i, title in enumerate(EIGHT_D_HEADINGS)}
    response["D2"]["body"] = "终检发现2件黑屏。"
    app[0].apply_document_snapshot([PreparedDocument(
        "irrelevant", "8D报告 可靠性试验", "test", "hash",
        (Chunk("irrelevant", "irrelevant", "8D报告 可靠性试验", "8D报告 双85试验"),))])
    with patch.object(app[1], "complete_json", return_value=response) as model:
        send(app, event("generated", text="生成8D报告：终检发现2件黑屏"))
        assert "参考文件节选（不能作为本案实绩）" not in json.loads(model.call_args.args[1])
        assert "本次附件提取记录" not in json.loads(model.call_args.args[1])
        assert "附录：资料依据与核对记录" not in report_text(report_doc(app[2]))
        assert model.call_count == 1 and model.call_args.kwargs["purpose"] == "eight_d_generation"
        assert "终检发现2件黑屏" in model.call_args.args[1]
        ps = [p.text for p in report_doc(app[2]).paragraphs]
        assert ps[ps.index("D2 问题描述")+1:ps.index("D2 问题描述")+3] == ["终检发现2件黑屏。", "【待补充】问题描述记录"]
        del response["D4"]
        send(app, event("incomplete-draft", text="生成8D报告：终检发现2件黑屏"))
        assert len(app[2].files) == 1 and "章节不完整" in app[2].replies[-1][1]

def test_m4_eight_d_keeps_requested_source_in_model_and_word(app):
    from feishu_rag.report_document import EIGHT_D_HEADINGS
    app[1].model = "MiniMax-M4"
    title, body = "终检复核办法", "检验员核对样品标识。"
    app[0].apply_document_snapshot([PreparedDocument(
        "inspection", title, "test", "hash", (Chunk("insp", "inspection", title, body),),
        markdown=body, document_version="A1")])
    sections = {f"D{i}": {"body": heading, "missing": ""} for i, heading in enumerate(EIGHT_D_HEADINGS)}
    with patch.object(app[1], "complete_json", return_value=sections) as model:
        send(app, event("requested-source", text="根据《终检复核办法》生成8D报告：终检发现2件黑屏"))
    assert body in json.loads(model.call_args.args[1])["参考文件节选（不能作为本案实绩）"]
    text = report_text(report_doc(app[2]))
    assert title in text and body in text and "版本 A1" in text

def test_learning_catalog_choice_picture_and_context(app):
    from io import BytesIO
    from PIL import Image
    send(app, event("study-menu", text="今日学习"))
    menu = app[2].replies[-1][1]
    assert "第1天" in menu and "第5天" in menu and app[1].calls == 0
    content = {"lesson": "记录终检现象，先核对送检总数。自测：能计算不良率吗？答：不能。",
               "labels": ["终检黑屏", "两件异常品", "送检总数", "编号可追溯"]}
    with patch.object(app[1], "complete_json", return_value=content) as model, patch.object(
            app[2], "upload_lesson_image", create=True, return_value="img-1") as upload, patch.object(
            app[2], "reply_illustrated_lesson", create=True) as reply:
        send(app, event("day-selected", text="1"))
        assert model.call_args.kwargs["purpose"] == "quality_learning"
        assert Image.open(BytesIO(upload.call_args.args[0])).size == (1080, 510)
        assert "第1天" in reply.call_args.args[1] and reply.call_args.args[2] == "img-1"
        send(app, event("next-text", text="下一课，只要文字"))
        assert "第2天" in app[2].replies[-1][1] and upload.call_count == 1
    from feishu_rag.quality_learning import study_request
    assert study_request("1", app[0].quality_context("other", "chat-a")) is None
    assert study_request("140025", app[0].quality_context("user-a", "chat-a")) is None
    assert study_request("第3天：终检发现黑屏").topic == "终检发现黑屏"


def test_learning_source_and_missing_document(app):
    from feishu_rag.quality_learning import study_answer, Study
    from feishu_rag.models import RetrievalScope
    part = "终检员记录产品编号。"
    app[0].apply_document_snapshot([PreparedDocument(
        "doc", "终检学习说明", "doc", "hash", (Chunk("doc", "doc", "终检学习说明", part),),
        space_id="quality", markdown=part, document_version="B0")])
    with patch.object(app[1], "complete_json", return_value={"lesson": "核对样品编号。", "labels": ["现象","范围","数据","描述"]}) as model:
        result = study_answer(app[3], Study(1, "《终检学习说明》", True), RetrievalScope(frozenset({"other"})))
        assert result.status == "missing" and model.call_count == 0
        send(app, event("learn-doc", text="学习《终检学习说明》，纯文字"))
        assert part in model.call_args.args[1] and "版本 B0" in app[2].replies[-1][1]


def test_history_does_not_steal_incoming_topics_or_short_followups(app):
    ws, task = _seed_named_control_plan_and_unrelated_attachment(app)
    docs = []
    for key, name in enumerate(("导光板", "FPC&FPCA&PCBA", "膜材", "新材料")):
        title = f"HBW-PZ-LCM-SIP-{100+key} {name}来料检验规范.md"
        body = f"版本号: A0\n## 第 4 页\n{name}检验依据。\n厚度按图纸。\n外观不可有污渍。\n包装防护。"
        docs.append(PreparedDocument(str(key), title, str(key), str(key),
                                     (Chunk(str(key), str(key), title, body),), markdown=body))
    app[0].apply_document_snapshot(docs)
    inputs = []

    def reply(rules, data, **kwargs):
        assert kwargs["purpose"] == "answer" and "无关附件" not in data
        inputs.append(data)
        return {"answer": "厚度按图纸。", "evidence_quotes": ["厚度按图纸"]}

    with patch.object(app[1], "complete_json", side_effect=reply):
        for i, (question, name, detail) in enumerate([
            ("导光板来料", "导光板", ""), ("厚度呢", "导光板", "厚度"),
            ("外观呢", "导光板", "外观"), ("包装要求呢", "导光板", "包装"),
            ("FPC来料", "FPC", ""), ("厚度呢", "FPC", "厚度"),
            ("膜材检验", "膜材", ""), ("新材料来料", "新材料", ""),
        ]):
            send(app, event(f"route-{i}", text=question))
            answer = app[2].replies[-1][1]
            assert name in answer and "A0" in answer and "第4页" in answer
            assert detail in app[0].quality_context("user-a", "chat-a")[2]
            assert len(inputs) == i+1
        assert "导光板" not in inputs[5]
    assert not app[2].files and ws.active("user-a", "chat-a") == task
    assert not app[0].quality_context("user-b", "chat-a")
    assert not app[0].quality_context("user-a", "chat-b")
    send(app, event("explicit", text="请分析刚才上传的附件"))
    assert "资料草稿" in app[2].replies[-1][1]


def test_history_is_opt_in_for_general_questions_and_task_revisions(app):
    ws, task = _seed_named_control_plan_and_unrelated_attachment(app)
    with patch.object(app[3], "answer", return_value=RagAnswer("知识库回答", [])):
        for i, q in enumerate(("报销需要哪些附件？", "出差标准", "未收录部件来料", "附件审批流程是什么？", "质量分析报告怎么写？")):
            send(app, event(f"general-{i}", text=q))
            assert app[2].replies[-1][1] == "知识库回答"
    assert ws.active("user-a", "chat-a") == task
    for i, q in enumerate(("这份报告的根因有没有问题", "继续分析刚才的问题", "改成表格")):
        send(app, event(f"analysis-{i}", text=q))
        assert "资料草稿" in app[2].replies[-1][1]
    assert app[1].calls == 3


def test_incoming_respects_scope_expiry_and_evidence(app):
    store, model, feishu, rag = app
    _seed_named_control_plan_and_unrelated_attachment(app)
    title = "HBW-PZ-LCM-SIP-188 测试膜来料检验规范.md"
    body = "版本号: A2\n## 第 2 页\n1.检查环境\n5.3.4.1 外观按签样检查。"
    store.apply_document_snapshot([PreparedDocument("film", title, "film", "hash",
        (Chunk("film", "film", title, body),), space_id="QA", markdown=body)])
    item = rag.lookup_topic("测试膜来料")
    assert item == ("测试膜", "incoming", "")
    denied = RetrievalScope(frozenset({"other"}))
    assert rag.lookup_topic("测试膜来料", (), denied) is None
    assert rag.answer_quality_lookup(item, denied).status == "missing"
    assert model.calls == 0
    with patch.object(model, "complete_json", return_value={"answer": "套用其他型号", "evidence_quotes": ["虚构引文"]}):
        send(app, event("material-first", text="测试膜来料"))
    assert "待确认" in feishu.replies[-1][1] and "套用" not in feishu.replies[-1][1]
    assert store.quality_context("user-a", "chat-a") == item
    with patch("feishu_rag.store.time.time", return_value=2**34):
        assert store.quality_context("user-a", "chat-a") == ()
    with patch.object(model, "complete_json", return_value={"answer": "按签样检查", "evidence_quotes": ["按签样检查"]}):
        send(app, event("material-followup", text="外观呢"))
    assert "版本 A2" in feishu.replies[-1][1]
    send(app, event("material-source", text="原文"))
    assert "5.3.4.1" in feishu.replies[-1][1]
    assert not feishu.files


def test_short_explicit_attachment_eight_d_still_delivers_word(app):
    _seed_named_control_plan_and_unrelated_attachment(app)
    send(app, event("short-doc", text="根据这个附件生成8D"))
    assert "无关附件的私有记录" in report_text(report_doc(app[2]))


def test_general_and_item_sampling_values_are_not_silently_merged():
    from feishu_rag.quality_lookup import sampling_context
    source = {"第4页": "5.4.3 严重缺陷(MA)：AQL=0.25；\n1包装 MA\nAQL/\n0.65"}
    for field in ("", "包装", "抽样"):
        warnings, model_source = sampling_context(source, field)
        warning, = warnings
        assert "0.25" in model_source["第4页"] and "0.65" not in model_source["第4页"]
        assert "0.65" in source["第4页"]
        assert "待确认" in warning and "0.25" in warning and "0.65" in warning
    assert sampling_context(source, "厚度") == ([], source)
    assert not sampling_context({"正文": source["第4页"].replace("0.65", "0.25")}, "包装")[0]


def test_incoming_threshold_is_kept_with_condition_and_ambiguous_wording_flagged():
    from feishu_rag.quality_lookup import inspection_limits
    page = {"第4页": "7 焊盘漏镀 焊盘漏镀≥焊盘面积的1/5，不可接受。 ● /\n8 焊盘覆盖 不覆盖≥焊盘面积的1/5，不可接受允许 ● /"}
    rows = inspection_limits(page, "外观")
    assert rows[0] == ("第4页", "焊盘漏镀", "焊盘漏镀≥焊盘面积的1/5，不可接受。")
    assert "待确认" in rows[1][2]
    assert inspection_limits(page, "包装") == []


def test_combined_spec_excludes_other_material_across_pages():
    from feishu_rag.quality_lookup import material_pages
    pages = {"第4页": "通用条款\n5.6 FPC检验标准：\n焊盘", "第5页": "导线\n5.7 FPCA&PCBA检验标准：",
             "第6页": "零件浮起\n5.8 检验注意事项\n共同要求"}
    assert material_pages(pages, "FPC")["第6页"] == "5.8 检验注意事项\n共同要求"
    assert material_pages(pages, "PCBA")["第4页"] == "通用条款"
    assert "零件浮起" in material_pages(pages, "FPCA")["第6页"]


def test_unmatched_quote_still_allows_verified_rows_only(app):
    body = "## 第 4 页\n5.6 FPC检验标准：\n7 焊盘漏镀 焊盘漏镀≥焊盘面积的1/5，不可接受。 ● /"
    title = "HBW-PZ-LCM-SIP-010 FPC&FPCA来料检验规范.md"
    app[0].apply_document_snapshot([PreparedDocument("demo", title, "p", "digest",
        (Chunk("i", "demo", title, body),), markdown=body, document_version="A2")])
    with patch.object(app[1], "complete_json", return_value={"answer": "错误回答", "evidence_quotes": ["虚假引文"]}):
        send(app, event("verified-only", text="FPC外观"))
    answer = app[2].replies[-1][1]
    assert "错误回答" not in answer and "部分检验条款" in answer
    assert "焊盘漏镀≥焊盘面积的1/5" in answer and "第4页" in answer


def test_five_why_current_document_and_scoped_followups(app):
    title = "5Why问题分析方法.md"
    md = ("版本：V1.0\n## 2.1 基本原则\n* 核对实物\n## 2.2 标准流程\n"
          + "\n".join(f"| {i} | 步骤{i} | 交付物{i} |" for i in range(1, 11)))
    app[0].apply_document_snapshot([
        PreparedDocument("why", title, "why", "why", (Chunk("why", "why", title, md),), markdown=md)
    ])
    q = "5Why问题分析方法有哪些"
    send(app, event("ask", text=q))
    first = app[2].replies[-1][1]
    assert all(t in first for t in ("核对实物", "10、步骤10", "V1.0"))
    send(app, event("more", text="标准流程"))
    assert "交付物10" in app[2].replies[-1][1] and "核对实物" not in app[2].replies[-1][1]
    assert not app[1].calls
    restricted = RetrievalScope(allowed_space_ids=frozenset({"other"}))
    assert app[3].answer(q, restricted).status == "missing"


def test_chinese_lists_preserve_link_protection():
    from feishu_rag.rag import UNSAFE_ANSWER

    sample = "1.准确定义问题\n2.确认失效模式"
    assert RagService._clean_answer(sample) == "1、准确定义问题\n2、确认失效模式"
    for suffix in ("https://example.com", "示例.公司", "1.测试/abc", "example.com"):
        assert RagService._clean_answer(sample + "\n" + suffix) == UNSAFE_ANSWER


def _brief(kind="8D", quote="终检发现2件黑屏"):
    from feishu_rag.report_slides import _sections

    items = {code: {"fact": "", "action": "同条件复测", "proof": "核对复测结果"}
             for _, fields in _sections(kind) for code, _ in fields}
    items["D2" if kind == "8D" else "issue"].update(fact=quote, action="补送检总数和逐件编号", proof="送检总数及逐件编号")
    return {"subject": "终检黑屏调查", "lead": quote, "items": items}


@pytest.mark.parametrize(("label", "kind", "pages"), [
    ("8D报告PPT", "8D", 5), ("PPT版RCA报告", "RCA", 4), ("FA报告，PPT格式", "FA", 4),
])
def test_editable_ppt_delivered_and_can_be_read_back(app, label, kind, pages):
    client = app[2]
    with patch.object(app[1], "complete_json", return_value=_brief(kind)) as model, \
            patch.object(client, "upload_pptx", create=True, side_effect=client.upload_docx) as upload:
        send(app, event("slides", text=f"生成{label}：终检发现2件黑屏。A01复测恢复，A02仍黑屏。"))
    assert model.call_args.kwargs["purpose"] == "quality_slides"
    assert "并列" in model.call_args.args[0] and "封面突出" in model.call_args.args[0]
    upload.assert_called_once()
    name, body = client.files[0]
    assert name.endswith(".pptx") and kind in name and ("slides", "file-output") in client.replies
    slides = Presentation(BytesIO(body)).slides
    assert len(slides) == pages and any(shape.has_table for shape in slides[1].shapes)
    text = parse_inline(name, body).text
    if kind == "8D":
        assert "单凭全检结果不能确认问题已消除" in text
        assert "只补缺项" in text and "补送检总数和逐件编号" not in text
    assert all(t in text for t in ("A01复测恢复，A02仍黑屏", "送检总数及逐件编号", "同条件复测"))


@pytest.mark.parametrize("error", ["missing", "quote", "quantity", "unsafe"])
def test_invalid_ppt_not_sent(app, error):
    response = _brief()
    if error == "missing":
        del response["items"]["D2"]
    if error == "quote":
        response["items"]["D4a"]["fact"] = "已确认连接器松动"
    if error == "quantity":
        response["items"]["D6"]["proof"] = "验证100件"
    if error == "unsafe":
        response["items"]["D2"]["action"] = "访问https://example.com"
    with patch.object(app[1], "complete_json", return_value=response):
        send(app, event("invalid", text="终检发现2件黑屏，生成8D报告PPT"))
    assert not app[2].files and "未生成" in app[2].replies[-1][1]


def test_deepseek_word_preserves_records_and_ignores_extra_sections(app):
    app[1].model = "deepseek-v4-flash"
    response = _brief()
    response["items"]["extra"] = {"fact": "额外推测"}
    with patch.object(app[1], "complete_json", return_value=response) as model:
        send(app, event("word", text="生成8D报告：终检发现2件黑屏，复测一件恢复"))
    assert model.call_args.kwargs["purpose"] == "eight_d_generation"
    name, body = app[2].files[0]
    text = parse_inline(name, body).text
    assert name.endswith(".docx") and "复测一件恢复" in text and "额外推测" not in text


def test_ppt_from_attachment_fenced_at_delivery(app):
    send(app, event("file", "file"))
    client = app[2]
    client.on_upload = lambda: send(app, event("clear", text="清空附件"))
    with patch.object(app[1], "complete_json", return_value=_brief(quote="附件记录了待复测异常")), \
            patch.object(client, "upload_pptx", create=True, side_effect=client.upload_docx) as upload:
        send(app, event("ppt", text="根据附件生成8D报告PPT"))
    upload.assert_called_once()
    assert ("ppt", "file-output") not in client.replies


@pytest.mark.parametrize("text", ["不要生成8D报告PPT", "能不能生成PPT报告？", "查找8D报告PPT", "客户要求，生成8D报告PPT"])
def test_ppt_generation_requires_direct_instruction(text):
    from feishu_rag.report_document import parse_document_request

    assert parse_document_request(text) is None


@pytest.mark.parametrize("query", [
    "搜索一下HBW-PZ-LCM-WI-046 A1 HJR140025D 控制计划",
    "HBW-PZ-LCM-WI-046  A1  HJR140025D  控制计划",
    "帮我查找《HBW-PZ-LCM-WI-046 A1 HJR140025D 控制计划》",
    "搜索一下140025控制计划",
])
def test_control_plan_search_uses_current_copy_and_table_without_generation(app, query):
    title = "HBW-PZ-LCM-WI-046  A1   HJR140025D 控制计划(1).md"
    body = ("## Sheet1\n| 控制计划编号/版次：HBW-PZ-LCM-WI-046 A1 | NaN |\n"
            "| 1 | 来料检验 | NaN | - | - | 1 | LCD | - | 外观检查 | ★ | 表面划伤 |\n" + "内容\n" * 700)
    app[0].apply_document_snapshot([
        PreparedDocument(k, title, k, k, (Chunk(k, k, title, body),), space_id="quality", markdown=body)
        for k in ("first", "second")
    ])
    send(app, event("prior", "file"))
    send(app, event("find", text=query))
    assert app[1].calls == 0
    assert app[2].files == [(title, body)]
    assert any("版本：A1" in text and "来料检验" in text and "外观检查" in text and "NaN" not in text
               for _, text in app[2].replies)
    hidden = app[3].answer(query, RetrievalScope(frozenset({"other"})))
    assert not hidden.markdown and "来料检验" not in hidden.text


def test_named_plan_search_never_changes_revision_or_part(app):
    title = "HBW-PZ-LCM-WI-901 A1 HJR731024D 控制计划(1).xlsx"
    app[0].apply_document_snapshot([PreparedDocument(
        "feishu:quality:sheetNode", title, "wiki/quality/sheetNode", "hash", (), "quality",
        parser_version="wiki-original-v1")])
    for i, (version, part) in enumerate([("A2", "731024D"), ("A1", "731025D"), ("A1", "731024D")]):
        send(app, event(str(i), text=f"搜索一下HBW-PZ-LCM-WI-901 {version} HJR{part} 控制计划"))
        assert ("wiki/sheetNode" in app[2].replies[-1][1]) == (i == 2)
    assert app[1].calls == 0


def test_copy_number_does_not_hide_source_conflict_or_change_ordinary_questions(app):
    title = "HBW-PZ-LCM-WI-901 A1 HJR731024D 控制计划"
    app[0].apply_document_snapshot([
        PreparedDocument(k, title + k + ".md", k, k, (Chunk(k, k, title, k),), markdown=k)
        for k in ("(1)", "(2)")
    ])
    assert app[3].answer("搜索一下" + title).status == "ambiguous"
    assert app[3].answer_named_document(title + "的检验频率是多少？") is None
    assert app[3].answer_named_document(title + "(2)").text.endswith("(2)")


@pytest.mark.parametrize("query", ["控制计划", "查询控制计划", "QCP", "Control Plan"])
def test_control_topic_uses_only_visible_plan_without_llm(app, query):
    _seed_named_control_plan_and_unrelated_attachment(app)
    send(app, event("plans", text=query))
    assert "同料号现行控制计划核验标记" in app[2].replies[-1][1]
    assert app[1].calls == 0
    assert app[3].answer(query, RetrievalScope(frozenset({"hidden"}))).status == "missing"


def test_control_topic_disambiguates_and_respects_previous_model(app):
    docs = []
    for part in ("731024", "731025"):
        title = f"HJR{part}D 控制计划"
        docs.append(PreparedDocument(part, title, part, part, (Chunk(part, part, title, part),), markdown="正文" + part))
    app[0].apply_document_snapshot(docs)
    send(app, event("catalog", text="控制计划"))
    assert "共 2 份" in app[2].replies[-1][1]
    send(app, event("model", text="731025D"))
    send(app, event("choose", text="控制计划"))
    assert "正文731025" in app[2].replies[-1][1] and not app[1].calls


def test_multilevel_bom_title_without_bom_acronym(app):
    title = "HJR140025D 多阶材料用量清单"
    app[0].apply_document_snapshot([PreparedDocument("bom", title, "bom", "hash",
        (Chunk("bom", "bom", title, "材料明细"),), markdown="材料明细")])
    assert "材料明细" in app[3].answer("BOM多阶材料用量清单140025D").text
    assert app[3].answer("BOM多阶材料用量清单140026D").status == "missing"


@pytest.mark.parametrize("label", ["生成8D报告", "生成8D报告，PPT模板", "生成8D报告PPT"])
def test_company_8d_route_with_model_outage(app, tmp_path, monkeypatch, label):
    from feishu_rag import company_8d
    from feishu_rag.llm import DeepSeekError
    from feishu_rag.report_document import parse_document_request

    master = tmp_path / "master.pptx"
    master.touch()
    monkeypatch.setattr(company_8d, "MASTER", master)
    query = "抽检32PCS，来料保护膜气泡6PCS，" + label
    request = parse_document_request(query)
    assert request.records == "抽检32PCS，来料保护膜气泡6PCS"
    assert company_8d.requested(request)
    with patch.object(app[1], "complete_json", side_effect=DeepSeekError("offline")), \
            patch.object(company_8d, "render", return_value=b"redacted") as render:
        answer = app[3].answer(query)
    assert answer.pptx == b"redacted" and not answer.docx and "模型分析暂不可用" in answer.text
    assert render.call_args.args[0].records == request.records
    assert not company_8d.requested(parse_document_request("生成8D Word报告：发现黑屏"))
    assert not company_8d.requested(parse_document_request("审核8D报告：检查正文"))


def test_company_word_fallback_with_model_outage(app):
    from feishu_rag.llm import DeepSeekError
    app[1].model = "deepseek-v4-flash"
    with patch.object(app[1], "complete_json", side_effect=DeepSeekError("offline")):
        answer = app[3].answer("生成8D Word报告：终检发现2件黑屏")
    assert answer.docx and not answer.pptx and "模型分析暂不可用" in answer.text
    assert "终检发现2件黑屏" in parse_inline(answer.filename, answer.docx).text


@pytest.fixture
def company_bubble(tmp_path, monkeypatch):
    from feishu_rag import company_8d

    master = tmp_path / "company_8d.pptx"
    master.touch()
    monkeypatch.setattr(company_8d, "MASTER", master)
    return "●到料数：701PCS\n●检验数&不良数：32PCS&6pcs\n●不良率：18.8%\n●不良现象：抽检32PCS，来料保护膜气泡6PCS\n"


@pytest.mark.parametrize("command", ["生成8D报告，PPT模板", "生成8D报告", "生成8D报告PPT"])
def test_company_bubble_keeps_original_data_and_ignores_unused_fields(app, company_bubble, command):
    from feishu_rag import company_8d

    response = _brief(quote="来料保护膜气泡6PCS")
    response["items"]["D2"]["action"] = "记录6件不良品的编号"
    response["items"]["D4a"].update(fact="来料保护膜气泡6PCS", action="核对6件样品的贴膜记录")
    with patch.object(app[1], "complete_json", return_value=response) as model, \
            patch.object(company_8d, "render", return_value=b"draft") as render:
        answer = app[3].answer(company_bubble + command)
    assert answer.pptx == b"draft" and "已生成可编辑的公司版" in answer.text
    assert model.call_count == 1 and model.call_args.kwargs["purpose"] == "quality_slides"
    req, _, items, _ = render.call_args.args
    assert req.records == company_bubble.strip()
    assert items["D4a"]["action"] == "核对6件样品的贴膜记录"
    assert "fact" not in items["D4a"] and "D2" not in items


@pytest.mark.parametrize("invalid", ["追加100件", "追加16 PCS", "按6批验证", "达到8%", "核查0.6mm",
                                     "复测 99 μm", "https://example.com", "过长内容" * 20, None])
def test_company_bad_advice_cannot_block_other_sections(app, company_bubble, invalid):
    from feishu_rag import company_8d

    response = _brief(quote="来料保护膜气泡6PCS")
    response["items"]["D6"].update(action=invalid, proof="关联判据也不能保留")
    with patch.object(app[1], "complete_json", return_value=response), \
            patch.object(company_8d, "render", return_value=b"draft") as render:
        answer = app[3].answer(company_bubble + "生成8D报告，PPT模板")
    assert answer.pptx and "D6" in answer.text
    req, _, items, _ = render.call_args.args
    assert "D6" not in items and items["D4a"]["action"] == "同条件复测"
    assert "701PCS" in req.records and "32PCS&6pcs" in req.records and "18.8%" in req.records


@pytest.mark.parametrize("bad", [{}, {"items": []}, {"items": {"D6": "无效"}}])
def test_company_malformed_advice_returns_facts_only(app, company_bubble, bad):
    from feishu_rag import company_8d

    with patch.object(app[1], "complete_json", return_value=bad), \
            patch.object(company_8d, "render", return_value=b"draft") as render:
        answer = app[3].answer(company_bubble + "生成8D报告，PPT模板")
    assert answer.pptx and "事实初稿" in answer.text
    assert not render.call_args.args[2]


def test_company_fallback_cannot_expose_unsafe_input_or_oversized_attachment(app, company_bubble):
    from feishu_rag import company_8d
    from feishu_rag.report_document import parse_document_request

    with patch.object(company_8d, "render") as render:
        answer = app[3].answer(company_bubble + "https://example.com\n生成8D报告，PPT模板")
        assert not answer.pptx
        request = parse_document_request("根据附件生成8D报告PPT")
        task = {"materials": [{"text": "泡" * 60001, "warnings": []}]}
        assert not app[3].answer_document(request, task=task).pptx
        assert not app[1].calls
        render.assert_not_called()


@pytest.mark.parametrize(("source", "advice"), [
    ("抽检32 PCS，气泡6pcs", "核对6件异常品"),
    ("抽检32件，气泡6件", "核对6 PCS 异常品"),
    ("抽检32件，气泡６ＰＣＳ", "核对6件异常品"),
])
def test_generic_brief_accepts_equivalent_piece_count(app, source, advice):
    response = _brief(quote=source)
    response["items"]["D4a"]["action"] = advice
    with patch.object(app[1], "complete_json", return_value=response):
        answer = app[3].answer(source + "，生成8D报告PPT")
    assert answer.pptx and advice in parse_inline(answer.filename, answer.pptx).text


def test_company_accepts_unique_advice_ids_without_guessing_positions():
    from feishu_rag.company_8d import _checked_advice

    result = {"items": [
        {"id": "D6", "action": "选择独立批次", "proof": "核对验收标准"},
        {"id": "D7", "action": "评估修订检验规范"},
        {"id": "D7", "action": "冲突内容"},
        {"id": "D4a", "action": "仅更改贴附方式", "proof": "若气泡随条件改变则支持该假设"},
        {"id": "D4b", "action": "追加100件", "proof": "不应保留"},
        {"id": ["D8"], "action": "不应保留"},
    ]}
    checked = _checked_advice(result, "抽检32PCS，气泡6PCS", RagService._unsafe_report_text)
    assert set(checked) == {"D4a", "D6"}
    assert checked["D4a"]["action"] == "仅更改贴附方式"


def test_ppt_retry_suffix_is_not_a_case_record():
    from feishu_rag.report_document import parse_document_request

    command = "生成8D报告，PPT模板，再试一次"
    assert parse_document_request(command).records == ""
    assert parse_document_request("保护膜气泡6PCS，" + command).records == "保护膜气泡6PCS"
    assert parse_document_request(command + "后仍有气泡").records == "再试一次后仍有气泡"


@pytest.mark.parametrize(("record", "expected"), [
    ("到料701PCS，抽检32PCS，来料保护膜气泡6PCS，不良率18.8%",
     {"到料数": "701PCS", "抽检数": "32", "不良数": "6", "不良率": "18.8%"}),
    ("抽检32 pcs，保护膜气泡6 件", {"抽检数": "32", "不良数": "6"}),
    ("抽检32件，抽检36件，气泡6个", {}),
    ("不良现象：终检发现2件黑屏", {"不良数": "2"}),
    ("抽检3 2件，气泡6个", {}),
    ("抽检32件，其中6件气泡", {"抽检数": "32", "不良数": "6"}),
    ("抽检32PCS，已排除气泡6PCS，目标不良率1%", {"抽检数": "32"}),
])
def test_8d_inline_counts_require_unambiguous_roles(record, expected):
    from feishu_rag.company_8d import _inline_counts
    assert _inline_counts(record) == expected


@pytest.mark.parametrize("query", ["审核报告问题", "审核附件中的8D报告", "请帮我审核这份报告", "审核PPT"])
def test_review_company_ppt_routes_to_compact_review(app, query):
    from feishu_rag.report_document import QUALITY_SECTIONS

    text = ("## 第1页\n示例屏 8D分析改善报告\n## 第3页\nD1.异常描述 | \n抽检32件，气泡6件\n"
            "## 第12页\nD4.原因分析    | 原因结论\n尚无已验证的发生原因\nD8.成果分享")
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment(text)):
        send(app, event("report-ppt", "file", filename="示例报告.pptx"))
    result = {key: {"quote": "", "finding": "待核对", "action": "补充原始记录"} for key in QUALITY_SECTIONS}
    result["问题描述"] = {"quote": "抽检32件，气泡6件", "finding": "仅样本比例", "action": "补充样本编号"}
    with patch.object(app[1], "complete_json", return_value=result) as model:
        send(app, event("review-ppt", text=query))
    assert model.call_count == 1 and model.call_args.kwargs["purpose"] == "document_report"
    assert app[2].files[0][0].endswith(".docx")
    body = report_text(report_doc(app[2]))
    assert "第3页" in body and "补充样本编号" in body and all(k in body for k in result)


@pytest.mark.parametrize("line", [
    "D1.异常描述 | https://example.com", "D1.异常描述/secret", "D1.异常描述.com",
    "D4.原因分析 | 密码：P@ssw0rd", "D2.示例", "D3.临时对策:8888", "D4.原因分析 | 10.1.1.1",
])
def test_review_headings_do_not_allow_links_or_secrets(app, line):
    assert RagService._unsafe_report_text("D1.异常描述 | \n" + line)
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment("8D分析报告\n" + line)):
        send(app, event("external", "file", filename="不安全报告.pptx"))
    send(app, event("review", text="审核报告问题"))
    assert not app[2].files and not app[1].calls


def test_company_review_accepts_only_matching_section_titles():
    lines = ["D1.异常描述 |", "D2.成立团队", "D3.临时对策    |", "D4.原因分析 | 根因排查",
             "D5.改善措施", "D6.效果追踪", "D7.标准化", "D8.成果分享"]
    assert not RagService._unsafe_report_text("\n".join(lines))
    assert RagService._unsafe_report_text("D1.成果分享")
    assert RagService._unsafe_report_text("D8.成果分享?redirect")


def test_implicit_report_review_while_upload_pending(app):
    from feishu_rag.report_document import QUALITY_SECTIONS

    reply = {key: {"quote": "", "finding": "待核对", "action": "补原始记录"} for key in QUALITY_SECTIONS}
    app[2].on_download = lambda: send(app, event("review-in-flight", text="审核报告问题"))
    with patch.object(app[1], "complete_json", return_value=reply) as model, patch(
            "feishu_rag.web.parse_attachment", return_value=ParsedAttachment("8D分析报告\nD1.异常描述\n不良现象为黑屏")):
        send(app, event("pptx-input", "file", filename="试验.pptx"))
    messages = [text for mid, text in app[2].replies if mid == "review-in-flight"]
    assert "正在处理" in messages[0] and "file-output" in messages
    assert model.call_count == 1 and model.call_args.kwargs["purpose"] == "document_report"


@pytest.mark.parametrize("source", ["1-2,4", [1, 2, 4], "2、4", 2])
def test_review_can_ground_model_line_ranges(app, source):
    from feishu_rag.report_document import QUALITY_SECTIONS

    text = "## 第3页\nD1.异常描述 |\n抽检32件，气泡6件\n## 第4页\n照片\n待补异常照片"
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment(text)):
        send(app, event("ppt", "file", filename="8D报告.pptx"))
    reply = {k: {"source": source, "finding": "已有样本记录", "action": "补判定依据"} for k in QUALITY_SECTIONS}
    with patch.object(app[1], "complete_json", return_value=reply):
        send(app, event("review", text="审核报告问题"))
    body = report_text(report_doc(app[2]))
    assert "第3页" in body and "抽检32件，气泡6件" in body
    reply["问题描述"]["source"] = "2-999999999"
    with patch.object(app[1], "complete_json", return_value=reply):
        send(app, event("invalid", text="审核附件中的8D报告"))
    assert len(app[2].files) == 1 and "未匹配原文" in app[2].replies[-1][1]


_CASE_A = "●机型：样品甲\n●到料数：701PCS\n●检验数&不良数：32PCS&6pcs\n●不良现象：来料保护膜气泡6PCS"
_CASE_B = "机型：样品乙\n批次：乙批\n不良现象：终检发现2件黑屏"


def test_private_records_then_8d_keeps_identity_and_not_old_file(app):
    send(app, event("old", "file"))
    send(app, event("text-only", text=_CASE_A))
    assert "15分钟" in app[2].replies[-1][1] and "气泡6PCS" in app[2].replies[-1][1] and not app[1].calls
    assert "样品甲" not in "\n".join(app[0].connection.iterdump())
    for other in [dict(owner="user-b"), dict(chat="chat-b")]:
        send(app, event("cross" + str(other), text="生成8D报告", **other))
        assert not app[2].files
    send(app, event("next", text="生成8D报告"))
    body = report_text(report_doc(app[2]))
    assert "样品甲" in body and "气泡6PCS" in body and "待复测异常" not in body
    send(app, event("no-reuse", text="生成8D报告"))
    assert len(app[2].files) == 1
    assert AttachmentWorkspace(app[0]).active("user-a", "chat-a")["file_count"] == 1


def test_separate_cases_require_choice_and_no_duplicate_inputs(app):
    for i, text in enumerate((_CASE_A, _CASE_B, _CASE_A)):
        send(app, event(str(i), text=text))
    send(app, event("ambiguous", text="生成8D报告"))
    assert not app[2].files and "2份" in app[2].replies[-1][1]
    send(app, event("choose-b", text="生成8D报告，选2"))
    body = report_text(report_doc(app[2]))
    assert "样品乙" in body and "样品甲" not in body


@pytest.mark.parametrize("action", ["清空附件", "新任务", "140025", "expired", "upload", "unsafe"])
def test_previous_case_not_available_after_switch_or_expiry(app, action):
    send(app, event("record", text=_CASE_A))
    if action == "expired":
        with app[0].connection:
            app[0].connection.execute("UPDATE task_private.pending_report_cases SET expires_at=0")
    elif action == "upload":
        send(app, event("switch", "file"))
    elif action == "unsafe":
        send(app, event("switch", text=_CASE_B + "\n外链：https://example.com"))
    else:
        send(app, event("switch", text=action))
    send(app, event("ask", text="生成8D报告"))
    assert not app[2].files and not app[1].calls


def test_pending_case_can_be_revoked_during_delivery(app):
    send(app, event("case", text=_CASE_A))
    app[2].on_upload = lambda: send(app, event("cancel", text="结束本次任务"))
    send(app, event("use", text="生成8D报告"))
    assert app[2].files and ("use", "file-output") not in app[2].replies


def test_pending_case_never_overrides_explicit_or_combines_multiple_cases(app):
    send(app, event("first", text=_CASE_A))
    send(app, event("different", text=_CASE_B + "\n生成8D报告"))
    body = report_text(report_doc(app[2]))
    assert "样品甲" not in body and "样品乙" in body
    send(app, event("many", text=_CASE_A + "\n" + _CASE_B))
    assert "分开" in app[2].replies[-1][1]
    send(app, event("ask-again", text="生成8D报告"))
    assert len(app[2].files) == 1


def test_progress_notices_and_final_result_have_stable_order(app, monkeypatch):
    import threading
    from feishu_rag import web

    monkeypatch.setattr(web, "_NOTICE_DELAYS", (0.01, 0.02, 0.03), raising=False)
    notices = threading.Event()
    client = app[2]
    post = client.reply_text

    def record(mid, text):
        post(mid, text)
        if len(client.replies) == 3:
            notices.set()

    def slow(question):
        assert notices.wait(1)
        return RagAnswer("审核已完成", [])

    client.reply_text = record
    with patch.object(app[3], "answer", side_effect=slow):
        send(app, event("slow", text="生成8D报告：发现黑屏"))
    messages = [t for _, t in client.replies]
    assert len(messages) == 4 and messages[-1] == "审核已完成"
    assert all(t.startswith("【进度】") and "黑屏" not in t for t in messages[:3])
    assert all("报告" in t for t in messages[:3])


def test_failed_progress_notice_does_not_abort_or_repeat_calls(app, monkeypatch):
    import threading
    from feishu_rag import web

    monkeypatch.setattr(web, "_NOTICE_DELAYS", (0.01,), raising=False)
    attempted = threading.Event()
    original = app[2].reply_text

    def notify(mid, text):
        if text.startswith("【进度】"):
            attempted.set()
            raise RuntimeError("delivery unavailable")
        original(mid, text)

    def slow(question):
        assert attempted.wait(1)
        return RagAnswer("完成", [])

    app[2].reply_text = notify
    with patch.object(app[3], "answer", side_effect=slow) as answer:
        send(app, event("q", text="查一份资料"))
    assert app[2].replies == [("q", "完成")] and answer.call_count == 1


def test_active_repeat_suppressed_only_for_same_actor_and_chat(app):
    active = False

    def simulate(query):
        nonlocal active
        if not active:
            active = True
            send(app, event("same", text=query))
            send(app, event("other", text=query, owner="user-b"))
        return RagAnswer("正常结果", [])

    with patch.object(app[3], "answer", side_effect=simulate) as answer:
        send(app, event("first", text="复杂的品质报告问答"))
        send(app, event("later", text="复杂的品质报告问答"))
    assert answer.call_count == 3
    assert "重复" in dict(app[2].replies)["same"]
    assert dict(app[2].replies)["other"] == dict(app[2].replies)["later"] == "正常结果"


@pytest.mark.parametrize("fault", ["model", "invalid"])
def test_unavailable_model_has_a_final_reply_without_implicit_retry(app, fault):
    from feishu_rag.llm import DeepSeekError
    from feishu_rag.rag import RagResponseError

    exc = DeepSeekError if fault == "model" else RagResponseError
    with patch.object(app[3], "answer", side_effect=exc("sensitive diagnostic")) as answer:
        send(app, event("failed-model", text="查询品质问题"))
        assert send(app, event("failed-model", text="查询品质问题"))["status"] == "duplicate"
    assert len(app[2].replies) == 1 and answer.call_count == 1
    assert "sensitive" not in app[2].replies[0][1] and "重试" in app[2].replies[0][1]


def _quality_library(app):
    docs = [
        ("general", "HBW-PZ-LCM-SIP-941 LB 电测 SIP(1).md",
         "## 通用检验\n| 工程名：731024D LCM段电测SIP 文件编号：HBW-PZ-LCM-SIP-941 |\n"
         "| 产品型号 | NaN | LB（联宝）通用型号标准 | 版本 | NaN | A0 |\n通用判定不能代填。"),
        ("outer", "HBW-PZ-LCM-SIP-942 LB 外观检验 SIP.md",
         "## 通用外观\n| 产品型号 | LB联宝通用 | 版本 | A1 |\n仅适用已批准范围"),
        ("lamp", "HBW-PZ-LCM-SIP-917 灯条组件来料检验规范.md",
         "## 第 1 页\n版本号: A2\n## 第 4 页\n灯条组件来料检验规范正文。"),
        ("plan", "HBW-PZ-LCM-WI-946 A1 HJR731024D 控制计划(1).md",
         "| 控制计划编号/版次：HBW-PZ-LCM-WI-946 A1 | NaN |"),
        ("failure", "功能性不良分析原因资料库(1)(1).md",
         "| 序号 | 不良项目 | 可能导致原因 | 改善措施 |\n| 1 | 黑屏 | 连接不良 | 核对连接器 |\n"
         "| NaN | NaN | 偏移 | 核对工装 |\n| 2 | 亮线 | 原因待查 | 待确认 |"),
        ("method", "棱镜复盘法_解读版.md", "基于《棱镜复盘法\\_V0.8\\_20250813.pptx》整理\n"
         "# 3.1 PRIS四阶段\n| P：Problem | 问题描述 | 事实包 |\n| R：Root | 发生原因 | 证据链 |\n"
         "| I：Improvement | 改善行动 | 措施验证 |\n| S：System | 体系升级 | 标准更新 |\n"
         "# 3.3 时间原则\n复盘时间分配：问题回顾10%、根因分析60%、改善与体系30%"),
    ]
    app[0].apply_document_snapshot([
        PreparedDocument(k, title, k, k, (Chunk(k, k, title, md),), space_id="quality", markdown=md)
        for k, title, md in docs
    ] + [PreparedDocument("feishu:quality:excel946", "HBW-PZ-LCM-WI-946 A1 HJR731024D 控制计划(1).xlsx",
                          "wiki/quality/excel946", "original", (), "quality", parser_version="wiki-original-v1")])


@pytest.mark.parametrize("q", ["731024SIP", "731024 SIP", "SIP731024", "HJR731024D-SIP", "731024D的SIP"])
def test_sip_model_spacing_and_header_reference_are_not_approval(app, q):
    _quality_library(app)
    answer = app[3].answer(q)
    assert answer.status == "missing"
    assert all(x in answer.text for x in ["731024", "SIP-941", "工程名", "通用", "未核实"])
    assert "通用判定不能代填" not in answer.text and app[1].calls == 0
    assert "SIP-941" not in app[3].answer(q, RetrievalScope(frozenset({"other"}))).text


def test_sip_sequence_and_private_followups(app):
    _quality_library(app)
    for i, q in enumerate(["SIP", "SIP清单", "731024", "731024SIP", "通用", "SIP", "BOM"]):
        send(app, event(f"list-{i}", text=q))
        text = app[2].replies[-1][1]
        if i in (0, 1):
            assert "共 3 份" in text and "SIP-917" in text and "A2" in text and "A0" in text
        if i == 2:
            assert all(k in text for k in ("控制计划", "wiki/excel946", "图纸", "SIP-941", "BOM"))
        if i in (4, 5):
            assert "通用" in text and "SIP-941" in text and "SIP-942" in text and "SIP-917" not in text
        if i == 6:
            assert "731024" in text and "BOM" in text
    send(app, event("new-user", text="SIP", owner="second"))
    assert "SIP-917" in app[2].replies[-1][1]
    send(app, event("get-file", text="SIP-917"))
    assert "灯条组件来料检验规范正文" in app[2].replies[-1][1]
    assert not app[1].calls


@pytest.mark.parametrize("q", ["功能性不良Failure_Mode资料库", "Failure Mode", "失效模式库", "功能性不良资料库"])
def test_failure_mode_catalog_is_derived_from_sheet_and_scope(app, q):
    _quality_library(app)
    send(app, event("modes", text=q))
    text = app[2].replies[-1][1]
    assert "黑屏" in text and "亮线" in text and "NaN" not in text and "功能性不良分析原因资料库" in text
    send(app, event("failure-text", text="原文"))
    assert "连接不良" in app[2].replies[-1][1]
    assert not app[1].calls
    assert "黑屏" not in app[3].answer(q, RetrievalScope(frozenset({"other"}))).text


def test_prism_questions_have_verbatim_framework_and_version_boundary(app):
    _quality_library(app)
    send(app, event("prism", text="棱镜复盘法有哪些内容"))
    assert all(t in app[2].replies[-1][1] for t in ("事实包", "证据链", "措施验证", "标准更新", "原课件", "V0.8"))
    assert "版本：V0.8" not in app[2].replies[-1][1]
    send(app, event("prism-open", text="棱镜复盘法_解读版"))
    assert "原课件" in app[2].replies[-1][1] and not app[1].calls


def test_controlled_catalog_not_used_for_definitions_or_partial_ids():
    from feishu_rag.quality_lookup import quality_lookup
    for q in ("SIP的定义是什么", "BOM怎么展开", "X731024SIP", "7310247SIP", "审核附件里的SIP", "SIPOC"):
        assert quality_lookup(q) is None
    assert quality_lookup("通用") is None


def test_catalog_shortcuts_respect_other_parts_and_hidden_sources(app):
    _quality_library(app)
    scope = RetrievalScope(frozenset({"other"}))
    for q in ("SIP清单", "PFMEA", "BOM", "棱镜复盘法有哪些内容", "SIP-917", "731024"):
        result = app[3].answer(q, scope)
        assert result.status == "missing" and "灯条组件" not in result.text and "excel946" not in result.text
    assert "SIP-941" not in app[3].answer("731099SIP").text


def test_review_ppt_numbered_chinese_evidence_preserves_safety(app):
    from feishu_rag.report_document import QUALITY_SECTIONS
    text = ("## 第8页\nD4.原因分析 | 总结\n1.样品生产日期为：2025.08.01，退回样品复测；\n"
            "2.复测外观合格\n3.拆解确认排除外观NG/装配异物/油墨台阶/填充等风险；")
    answer = {k: {"source": "4", "finding": "拆解不能代替验证", "action": "补充验证数据"} for k in QUALITY_SECTIONS}
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment(text)):
        send(app, event("ppt-numbered", "file", filename="异常分析改善报告.pptx"))
    with patch.object(app[1], "complete_json", return_value=answer) as model:
        send(app, event("review-list", text="审核报告问题"))
    assert model.call_count == 1
    result = report_text(report_doc(app[2]))
    assert "第8页" in result and "排除外观NG/装配异物" in result
    assert "补充验证数据" in result


@pytest.mark.parametrize("tail", [
    "1.示例公司/abc", "1.样品生产日期为:8080/abc", "1.示例公司.中国",
    "1.样品生产日期为：2025.08.01，https://example.com",
    "1.测试安全口令：password=ThisMustStayBlocked", "1.示例公司/地址/文件",
])
def test_ppt_numbering_still_blocks_actual_addresses(app, tail):
    text = "## 第8页\nD4.原因分析 | 总结\n" + tail + "\n2.复测待确认\n3.仍需核对"
    with patch("feishu_rag.web.parse_attachment", return_value=ParsedAttachment(text)):
        send(app, event("ppt", "file", filename="异常分析改善报告.pptx"))
    send(app, event("review", text="审核报告问题"))
    assert not app[1].calls and not app[2].files


def _shopfloor(app):
    for k, title, text in [
        ("frame", "HBW-PZ-LCM-SIP-801 铝&铁框来料检验规范.md",
         "## 第 1 页\n版本号: A1\n## 第 6 页\n无关内容\n螺纹孔检验 螺纹孔不良\n"
         "1.螺纹孔生锈、堵塞、掉屑不接受\n2. 牙缝大且止规也可锁入不接受\n3.螺丝孔歪斜不接受\n目视 严重缺陷\n其他图示"),
        ("fixture", "HBW-GC-LCM-SOP-862 731024D FOB邦定阻抗量测作业指导书A0.md",
         "## 阻抗量测\n| 步骤1 | 步骤2 |\n| 放入治具 | 检查判定灯 |\n"
         "| 6.重点管理\\n6.4.IPQC需要首件确认。 | 9.异常反馈\\n9.1.异常通知当线管理人员。 |\n"
         "## 其他工序\n| 步骤1 |\n| 禁止混入其他工序 |"),
        ("strip", "HBW-PZ-LCM-SIP-867 灯条组件来料检验规范.md",
         "## 第 1 页\n版本号: A2\n## 第 4 页\n5.4抽样计划及允收水准\n"
         "5.4.1 抽样方案：按现行文件普通Ⅱ级抽样；\n5.4.3 严重缺陷(MA)：AQL=0.25；\n"
         "5.6检验项目及标准\n序号 项目 标准 检验方法 缺陷种类\n"
         "1 锡膏检查\n1.锡膏偏移焊盘≤0.11mm可接受。\n2 贴片外观\n1.贴反不接受。\n"
         "3\nFPC外形尺寸\n1.依图纸核对。\n## 第 5 页\n4 焊盘推力测试\n1.某支架规格，推力≧\n1.1kgf可接受。\n"
         "6.参考或支持性文件\n99 禁止把附录拼进判据\n"),
    ]:
        app[0].apply_document_snapshot([PreparedDocument(k, title, k, k, (Chunk(k, k, title, text),),
                                                          "quality", markdown=text)])


@pytest.mark.parametrize(("query", "terms"), [
    ("螺丝孔", ("SIP-801", "第6页", "生锈", "止规", "歪斜", "严重缺陷", "A1")),
    ("铝铁框来料检验中，螺丝孔如何判定？", ("SIP-801", "严重缺陷")),
    ("阻抗量测治具", ("SOP-862", "731024D", "放入治具", "IPQC", "异常通知")),
    ("731024 FOB邦定阻抗量测治具的操作步骤有哪些？", ("SOP-862", "检查判定灯")),
    ("灯条", ("SIP-867", "A2", "0.25", "0.11mm", "贴反", "FPC外形尺寸", "某支架规格", "1.1kgf")),
])
def test_short_quality_terms_use_current_scoped_evidence(app, query, terms):
    _shopfloor(app)
    send(app, event("keyword", text=query))
    result = app[2].replies[-1][1]
    assert all(term in result for term in terms), result
    assert "禁止" not in result and "其他图示" not in result and "无关内容" not in result
    send(app, event("source", text="原文"))
    assert terms[0] in app[2].replies[-1][1] and not app[1].calls


def test_shopfloor_private_scope_and_wrong_part(app):
    _shopfloor(app)
    assert "放入治具" not in app[3].answer("731025阻抗量测治具").text
    for q in ("螺纹孔", "阻抗量测治具"):
        assert app[3].answer(q, RetrievalScope(frozenset({"elsewhere"}))).status == "missing"
    assert not app[0].quality_context("other-user", "chat-a")


def test_sip_version_mismatch_never_silently_promotes_a_header(app):
    t = "HBW-PZ-LCM-SIP-876 灯条组件来料检验规范.md"
    md = "版本号: A0\n## 第 4 页\n1 规格 不可信的标准值。"
    app[0].apply_document_snapshot([PreparedDocument("v", t, "v", "v", (Chunk("v","v",t,md),),
                                                        "quality", document_version="A1", markdown=md)])
    assert "版本不一致" in app[3].answer("灯条").text
    assert "版本冲突" in app[3].answer("SIP清单").text
    assert "版本冲突" in app[3].answer("SIP-876").text


def test_numbered_inspection_table_keeps_threshold_conditions_and_ignores_partial_clauses():
    from feishu_rag.quality_lookup import inspection_overview

    source = {"第4页": "5.4.3 严重缺陷(MA)：AQL=0.15；\n序号 项目 标准 检验方法 缺陷种类\n"
                       "1 印刷\n1.偏移量≤0.21mm可接受。\n2 贴片\n1.不允许漏贴，漏贴不接受。\n"
                       "3 线材\n（整板）\n1.检查外观，凹陷不接受。\n4 焊接\n"
                       "1.当标称厚度为0.32mm时，实测≥0.46mm不接受；\n当标称厚度为0.40mm时，实测≥0.62mm不接受。"
                       "（注：图纸有要求的以图纸为准）\n",
              "第5页": "5 电测\n1.低电流下不亮不接受。\n下一条不完整的说明\n目视 MA\n6.参考资料\n8 材料 其他附件不接受。\n"}
    summary, cited = inspection_overview(source)
    assert cited == set(source) and all(x in summary for x in ("AQL=0.15", "0.21mm", "线材（整板）",
                                                               "0.32mm", "≥0.46mm", "≥0.62mm", "图纸为准"))
    assert "下一条" not in summary and "其他附件" not in summary
    assert inspection_overview({"正文": "1 贴片\n1.缺陷不接受。"}) == ("", set())
    assert inspection_overview({"第4页": source["第4页"].replace("4 焊接", "2 焊接")}) == ("", set())


def test_provider_split_routes_only_normal_answers_and_never_falls_back(app):
    from feishu_rag.llm import DeepSeekError
    from feishu_rag.report_document import QUALITY_SECTIONS

    store, main, feishu, _ = app
    qa = LLM()
    app_split = (store, main, feishu, RagService(store, main, qa_llm=qa))
    name = "演示 PFMEA"
    store.apply_document_snapshot([PreparedDocument("demo", name, "demo", "checksum",
        (Chunk("demo", "demo", name, "核对装配工序的定位销。"),), markdown="核对装配工序的定位销。")])
    reply = {"status": "answerable", "answer": "核对装配工序的定位销。", "clarifying_question": "",
             "evidence_quotes": ["核对装配工序的定位销"]}
    with patch.object(qa, "complete_json", return_value=reply) as ordinary:
        send(app_split, event("ask", text="演示 PFMEA 如何检查定位销？"))
        assert ordinary.call_count == 1 and ordinary.call_args.kwargs["purpose"] == "answer"
        send(app_split, event("catalog", text="SIP清单"))
        assert ordinary.call_count == 1 and not main.calls
        send(app_split, event("upload", "file"))
        send(app_split, event("attachment", text="分析附件"))
        assert main.calls == 1
        result = {k: {"quote": "", "finding": "待核对", "action": "补原始记录"} for k in QUALITY_SECTIONS}
        with patch.object(main, "complete_json", return_value=result) as review:
            send(app_split, event("review", text="审核8D报告：终检黑屏"))
            assert review.call_args.kwargs["purpose"] == "document_report"
        with patch.object(main, "complete_json", return_value=_brief()) as report, \
                patch.object(feishu, "upload_pptx", create=True, side_effect=feishu.upload_docx):
            send(app_split, event("make", text="终检发现2件黑屏，生成8D报告PPT"))
            assert report.call_args.kwargs["purpose"] == "quality_slides"
        assert ordinary.call_count == 1
        ordinary.side_effect = DeepSeekError("offline")
        send(app_split, event("ask-failure", text="演示 PFMEA 如何检查定位销？"))
        assert "重试" in feishu.replies[-1][1] and main.calls == 1


def test_production_provider_split_is_opt_in_and_secrets_stay_out_of_repr(tmp_path):
    from feishu_rag.config import Settings, ConfigError
    from feishu_rag.long_connection import _create_message_resources

    env = {"RAG_DB_PATH": str(tmp_path / "instance.db"), "FEISHU_APP_ID": "test",
           "FEISHU_APP_SECRET": "fake-app", "RAG_LLM_PROVIDER": "minimax",
           "MINIMAX_API_KEY": "fake-primary", "DEEPSEEK_API_KEY": "fake-secondary"}
    for split in (False, True):
        cfg = Settings.from_env(dict(env, RAG_QA_PROVIDER="deepseek" if split else ""))
        store, rag = _create_message_resources(cfg)
        try:
            assert rag.llm.model == cfg.deepseek_chunk_model == "MiniMax-M4"
            assert rag.qa_llm.model == ("deepseek-v4-flash" if split else "MiniMax-M4")
            assert (rag.qa_llm is rag.llm) == (not split)
            assert "fake-primary" not in repr(cfg) and "fake-secondary" not in repr(cfg)
        finally:
            store.close()
    for bad in [{"DEEPSEEK_API_KEY": ""}, {"DEEPSEEK_BASE_URL": "https://unknown.invalid"},
                {"RAG_QA_PROVIDER": "external"}]:
        with pytest.raises(ConfigError):
            Settings.from_env({**env, "RAG_QA_PROVIDER": "deepseek", **bad})


def _add_bom_original(store, title="BOM多阶材料用量清单731024D.xlsx", node="sheetBom"):
    store.apply_document_snapshot([PreparedDocument(
        "feishu:quality:" + node, title, "wiki/quality/" + node, node, (), "quality",
        parser_version="wiki-original-v1")])


@pytest.mark.parametrize("query", ["BOM多阶材料用量清单731024D", "731024 BOM", "731024D物料清单",
                                   "HJR731024D的BOM", "BOM731024D", "BOM多阶材料用量清单731024D.xlsx",
                                   "搜索一下BOM多阶材料用量清单731024D", "731024D的BOM原件",
                                   "BOM多阶材料用量清单731024D全文", "请提供731024D的BOM"])
def test_bom_routes_to_visible_original_before_copy(app, query):
    title = "BOM多阶材料用量清单731024D.md"
    app[0].apply_document_snapshot([PreparedDocument(
        "copy", title, "copy", "copy", (Chunk("c", "copy", title, "不能替代原件"),), markdown="不能替代原件")])
    _add_bom_original(app[0])
    _add_bom_original(app[0], "BOM多阶材料用量清单731025D.xlsx", "wrongPart")
    send(app, event("original", text=query))
    reply = app[2].replies[-1][1]
    assert "https://www.feishu.cn/wiki/sheetBom" in reply and "731024D.xlsx" in reply
    assert "wrongPart" not in reply and "不能替代原件" not in reply
    assert not app[2].files and not app[1].calls


def test_bom_followup_keeps_model_and_permissions(app):
    _quality_library(app)
    _add_bom_original(app[0])
    _add_bom_original(app[0], "731025D 多阶材料用量清单.xlsx", "otherBom")
    for i, query in enumerate(["731024", "731024SIP", "通用", "SIP", "BOM"]):
        send(app, event(f"bom-{i}", text=query))
        if i in (0, 4):
            reply = app[2].replies[-1][1]
            assert "wiki/sheetBom" in reply and "otherBom" not in reply
    standalone = app[3].answer("BOM").text
    assert "多份" in standalone and "otherBom" in standalone
    hidden = RetrievalScope(frozenset({"hidden"}))
    for query in ("731024", "BOM", "BOM多阶材料用量清单731024D.xlsx"):
        text = app[3].answer(query, hidden).text
        assert "sheetBom" not in text and "731024D.xlsx" not in text
    assert not app[1].calls


def test_bom_original_only_and_tombstone(app):
    _add_bom_original(app[0])
    assert "wiki/sheetBom" in app[3].answer("731024").text
    assert "sheetBom" not in app[3].answer("731027BOM").text
    app[0].apply_document_snapshot([], prune_prefix="feishu:quality:", retained=set())
    assert "sheetBom" not in app[3].answer("731024D BOM").text


def test_bom_preserves_current_duplicates_but_does_not_link_superseded_originals(app):
    for node in ("a", "b", "old"):
        _add_bom_original(app[0], node=node)
    with app[0].connection as db:
        db.execute("UPDATE document_versions SET lifecycle_state='superseded' WHERE source_id='feishu:quality:old'")
    for reply in (app[3].answer("731024BOM").text, app[3].answer("BOM多阶材料用量清单731024D全文").text):
        assert "多份" in reply and "wiki/a" in reply and "wiki/b" in reply and "wiki/old" not in reply
    for i, query in enumerate(["731024", "BOM原件", "原文", "全文"]):
        send(app, event(f"bom-links-{i}", text=query))
        assert "wiki/a" in app[2].replies[-1][1]
    assert not app[1].calls


def _sip_fixture(store, number="142", *, project="140025D", version="A0", file_code=None,
                 model="LB（联宝）通用型号标准", space="quality", node=None, indexed="", suffix=""):
    kind = "外观检验" if number == "142" else "电测"
    code = f"HBW-PZ-LCM-SIP-{number}"
    title = f"{code} LB LCM段{kind} SIP(1).md"
    md = (f"| 工程名：{project} LCM段{kind}SIP\u00a0\u00a0 文件编号： {file_code or code} 保密等级：一般 |\n"
          f"| 产品型号 | NaN | {model} | 适用工段 | LCM段 | 版本 | NaN | {version} |\n"
          f"合成{kind}检验项目{suffix}")
    sid = node or number
    store.apply_document_snapshot([PreparedDocument(
        sid, title, sid, sid, (Chunk(sid, sid, title, md),), space, document_code=code,
        document_version=indexed, markdown=md)])


@pytest.mark.parametrize("q", ["140025SIP", "HJR140025D-SIP", "SIP140025", "140025D 的 SIP 清单", "140025"])
def test_confirmed_general_sip_is_visible_on_model_and_catalog(app, q):
    _sip_fixture(app[0])
    _sip_fixture(app[0], "143")
    answer = app[3].answer(q)
    assert answer.status == "answerable"
    assert all(k in answer.text for k in ("已确认适用于 140025D", "通用", "SIP-142", "SIP-143", "外观", "电测", "客户专用要求优先"))
    assert answer.text.count("A0") == 2 and "适用性待核实" not in answer.text
    assert "未核实" not in answer.text and "缺少" not in answer.text
    assert not app[1].calls


def test_confirmed_sip_chain_keeps_model_applicability_and_short_code(app):
    _sip_fixture(app[0])
    _sip_fixture(app[0], "143")
    _add_bom_original(app[0], "BOM多阶材料用量清单140025D.xlsx")
    for i, q in enumerate(["140025", "140025SIP", "通用", "SIP", "电测", "外观", "BOM", "SIP-143"]):
        send(app, event(f"verified-{i}", text=q))
        answer = app[2].replies[-1][1]
        if q == "BOM":
            assert "wiki/sheetBom" in answer
            continue
        assert "已确认适用于 140025D" in answer and "客户专用要求优先" in answer
        if q in {"电测", "SIP-143"}:
            assert "合成电测" in answer and "SIP-142" not in answer
        elif q == "外观":
            assert "合成外观" in answer and "SIP-143" not in answer
        else:
            assert "SIP-142" in answer and "SIP-143" in answer
    assert not app[1].calls


@pytest.mark.parametrize("wrong", [
    dict(project="140025A"), dict(project="140025D / 990000D"), dict(project="140026D"),
    dict(version="A1"), dict(version="未注明", indexed="A0"), dict(indexed="B1"),
    dict(file_code="HBW-PZ-LCM-SIP-1420"), dict(number="942"), dict(model="其他客户通用标准"),
])
def test_sip_confirmation_never_transfers_to_unconfirmed_document(app, wrong):
    _sip_fixture(app[0], **wrong)
    for q in ["140025SIP", "140026SIP", "通用SIP", "SIP-142"]:
        assert "已确认适用" not in app[3].answer(q).text
    assert not app[1].calls


def test_sip_confirmation_respects_scope_conflicting_copies_and_sop_intent(app):
    _sip_fixture(app[0])
    _sip_fixture(app[0], "143", space="private")
    hidden = RetrievalScope(frozenset({"quality"}))
    text = app[3].answer("140025SIP", hidden).text
    assert "已确认适用" in text and "SIP-142" in text and "143" not in text
    assert "已确认适用" not in app[3].answer("140025电测SIP", hidden).text
    assert "已确认适用" not in app[3].answer("140025D电测作业指导书").text
    assert "已确认适用" not in app[3].answer("140025SIP", RetrievalScope(frozenset())).text
    _sip_fixture(app[0], node="duplicate", suffix="正文不同")
    assert "已确认适用" not in app[3].answer("140025SIP", hidden).text
    assert "SIP-142" not in app[3].answer("140025SIP").text


def test_company_8d_advice_timeout_delivers_one_fact_draft_and_no_model_claim(app, company_bubble):
    from feishu_rag import company_8d
    from feishu_rag.llm import AdviceTimeout

    app[2].upload_pptx = app[2].upload_docx
    with patch.object(app[1], "complete_json", side_effect=AdviceTimeout()) as call, \
            patch.object(company_8d, "render", return_value=b"facts") as render:
        for _ in range(2):
            send(app, event("same-id", text=company_bubble + "生成8D报告"))
    assert call.call_count == render.call_count == len(app[2].files) == 1
    assert call.call_args.kwargs["advice_timeout"] == 30
    req, materials, items, refs = render.call_args.args
    assert not items and "32PCS&6pcs" in req.records and "18.8%" in req.records
    answer = app[2].replies[-1][1]
    assert "30 秒" in answer and "事实初稿" in answer and "模型建议" in answer
    for topic in ("发生原因验证", "流出原因核查", "效果验证", "标准化", "结案评审"):
        assert topic in answer and any(topic in line for line in refs)


@pytest.mark.parametrize("q", [
    "731024D的BOM发给我", "请把BOM多阶材料用量清单731024D发给我", "我要731024的物料清单原文件",
    "发我731024D的BOM原始Excel", "731024DBOM下载一下",
    "BOM多阶材料用量清单731024D.md", "731024D的BOM调出附件",
])
def test_bom_original_request_phrases(app, q):
    _add_bom_original(app[0])
    _add_bom_original(app[0], "BOM多阶材料用量清单731025D.xlsx", "wrongItem")
    send(app, event("take-bom", text=q))
    reply = app[2].replies[-1][1]
    assert "wiki/sheetBom" in reply and "wrongItem" not in reply
    assert not app[2].files and not app[1].calls


def test_explicit_original_bom_never_returns_markdown_when_link_is_hidden(app):
    title = "BOM多阶材料用量清单731024D.md"
    app[0].apply_document_snapshot([PreparedDocument(
        "bom", title, "copy", "hash", (Chunk("cp", "bom", title, "表格副本"),), "public", markdown="表格副本")])
    _add_bom_original(app[0])
    hidden = RetrievalScope(frozenset({"public"}))
    for q in ("731024D BOM原件", "BOM多阶材料用量清单731024D.xlsx", "731024D的BOM原文件"):
        answer = app[3].answer(q, hidden)
        assert answer.status == "missing" and "原件" in answer.text
        assert "sheetBom" not in answer.text and "表格副本" not in answer.text
    for q in ("731024D的BOM发给我", "BOM多阶材料用量清单731024D.md"):
        assert "wiki/sheetBom" in app[3].answer(q).text


def test_fulltext_model_sip_keeps_selection_and_scoped_approval(app):
    _sip_fixture(app[0])
    _sip_fixture(app[0], "143")
    title = "HBW-GC-LCM-SOP-999 140025D LCM电测作业指导书.md"
    app[0].apply_document_snapshot([PreparedDocument(
        "sop", title, "sop", "sop", (Chunk("sp", "sop", title, "作业步骤"),), "quality", markdown="作业步骤")])
    for q in ("140025D SIP 全文", "请把140025SIP全文给我", "140025D的SIP原文"):
        text = app[3].answer(q).text
        assert "SIP-142" in text and "SIP-143" in text and "SOP-999" not in text
    for i, q in enumerate(["140025SIP", "原文", "140025D SIP-142", "140025D电测SIP全文"]):
        send(app, event(f"sip-full-{i}", text=q))
        text = app[2].replies[-1][1]
        assert "SIP-" in text and "客户专用要求优先" in text
        if i == 2:
            assert "合成外观" in text and "143" not in text
        if i == 3:
            assert "合成电测" in text and "142" not in text
    for q in ["140025D SIP-141", "140026D SIP-142", "140025DSIP-1420"]:
        answer = app[3].answer(q)
        assert "合成" not in answer.text and "已确认适用" not in answer.text
    assert not app[1].calls


@pytest.mark.parametrize("q", ["731024BOM和控制计划", "731024D控制计划及BOM", "731024的物料清单、控制计划原件"])
def test_combined_original_lookup_is_scoped_and_keeps_missing_link_explicit(app, q):
    _quality_library(app)
    _add_bom_original(app[0], "BOM多阶材料用量清单731025D.xlsx", "wrong")
    first = app[3].answer(q)
    assert "wiki/excel946" in first.text and "BOM" in first.text and "未找到" in first.text
    assert "wiki/wrong" not in first.text
    _add_bom_original(app[0])
    send(app, event("pair", text=q))
    reply = app[2].replies[-1][1]
    assert "wiki/sheetBom" in reply and "wiki/excel946" in reply and "wiki/wrong" not in reply
    assert "未找到" not in reply and "SIP" not in reply
    blocked = app[3].answer(q, RetrievalScope(frozenset({"another"})))
    assert blocked.status == "missing" and "wiki/" not in blocked.text
    send(app, event("pair-bom", text="BOM"))
    assert "wiki/wrong" not in app[2].replies[-1][1] and "wiki/sheetBom" in app[2].replies[-1][1]
    assert not app[2].files and not app[1].calls


def test_download_phrases_cannot_silently_downgrade_to_conversion(app):
    title = "BOM多阶材料用量清单731024D.md"
    app[0].apply_document_snapshot([PreparedDocument(
        "cp", title, "cp", "hash", (Chunk("cp", "cp", title, "表格副本"),), markdown="表格副本")])
    for q in ("请下载731024D的BOM", "把731024D的BOM原始Excel发给我", "731024D BOM原件发给我"):
        reply = app[3].answer(q)
        assert "原件" in reply.text and "表格副本" not in reply.text and reply.status == "missing"


def test_company_marks_only_missing_advice_and_keeps_valid_items(app, company_bubble):
    from feishu_rag import company_8d

    response = _brief(quote="来料保护膜气泡6PCS")
    del response["items"]["D6"]
    with patch.object(app[1], "complete_json", return_value=response), \
            patch.object(company_8d, "render", return_value=b"draft") as render:
        answer = app[3].answer(company_bubble + "生成8D报告")
    _, _, items, notes = render.call_args.args
    assert len(items) == 4 and "D6" not in items
    assert "D6 效果验证" in answer.text and "D7 标准化" not in answer.text
    assert "D6 效果验证" in notes[-1] and "D7 标准化" not in notes[-1]
