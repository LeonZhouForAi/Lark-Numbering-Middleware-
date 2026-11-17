import json
from unittest.mock import patch

import pytest

from feishu_rag.attachment_parse import ParsedAttachment
from feishu_rag.attachment_tasks import AttachmentWorkspace
from feishu_rag.rag import RagAnswer, RagService
from feishu_rag.store import IndexStore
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
