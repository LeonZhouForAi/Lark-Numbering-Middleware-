import json
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from docx import Document

from feishu_rag.feishu_client import FeishuClient, FeishuAPIError, FeishuReplyNotSentError
from feishu_rag.rag import RagAnswer
from feishu_rag.store import IndexStore, PreparedDocument
from feishu_rag.models import Chunk
from feishu_rag.web import handle_event


def event():
    return {"header": {"event_type": "im.message.receive_v1"}, "event": {
        "message": {"message_id": "markdown-request", "message_type": "text",
                    "content": json.dumps({"text": "完整输出报告"})},
    }}


def attachment_rag(store):
    markdown = "# 原因\n正文"
    store.apply_document_snapshot((PreparedDocument(
        "feishu:test:manual", "报告", "report.pptx", "v1",
        (Chunk("body", "feishu:test:manual", "报告", "正文"),), markdown=markdown,
    ),))
    revision = store.knowledge_revision()
    return SimpleNamespace(store=store, answer=lambda q: RagAnswer(
        "目录：原因、对策", [], markdown=markdown, filename="报告.md",
        document_source_id="feishu:test:manual", document_checksum="v1", knowledge_revision=revision,
    ))


def test_markdown_upload_is_cached_without_reextracting():
    calls = []
    def transport(url, headers, payload, timeout):
        calls.append((url, headers, payload))
        return 200, b'{"code":0,"data":{"file_key":"file-key"}}'
    client = FeishuClient("app", "secret", file_transport=transport)
    client._tenant_token, client._tenant_token_expires_at = "cached", time.time() + 300
    assert client.upload_markdown("报告.md", "# 完整正文\n内容") == "file-key"
    assert client.upload_markdown("报告.md", "# 完整正文\n内容") == "file-key"
    assert len(calls) == 1
    assert "multipart/form-data" in calls[0][1]["Content-Type"]
    assert "# 完整正文\n内容".encode() in calls[0][2]


def test_word_report_uses_im_multipart_with_original_docx_bytes_and_no_global_cache():
    stream = BytesIO()
    document = Document()
    document.add_paragraph("报告正文")
    document.save(stream)
    data = stream.getvalue()
    payloads = []

    def transport(url, headers, payload, timeout):
        assert url.endswith("/open-apis/im/v1/files")
        assert "multipart/form-data" in headers["Content-Type"]
        assert b'filename="document.docx"' in payload
        assert b"application/vnd.openxmlformats-officedocument.wordprocessingml.document" in payload
        assert "品质报告.docx".encode() in payload and data in payload
        payloads.append(payload)
        return 200, json.dumps({"code": 0, "data": {"file_key": f"word-{len(payloads)}"}}).encode()

    client = FeishuClient("app", "secret", file_transport=transport)
    client._tenant_token, client._tenant_token_expires_at = "cached", time.time() + 300
    assert client.upload_docx("品质报告.docx", data) == "word-1"
    assert client.upload_docx("品质报告.docx", data) == "word-2"


@pytest.mark.parametrize("name,text", [("../x.md", "内容"), ("x\r\n.md", "内容"), ("x.md", "")])
def test_upload_rejects_invalid_attachments_before_network(name, text):
    client = FeishuClient("app", "secret")
    with pytest.raises(ValueError):
        client.upload_markdown(name, text)


@pytest.mark.parametrize("body", [b"[]", b"null", b'{"code":0,"data":null}', b'{"code":0,"data":[]}', b'{"code":0,"data":{}}'])
def test_upload_rejects_malformed_success_payload(body):
    client = FeishuClient("app", "secret", file_transport=lambda *args: (200, body))
    client._tenant_token, client._tenant_token_expires_at = "cached", time.time() + 300
    with pytest.raises(FeishuAPIError):
        client.upload_markdown("report.md", "# 正文")


def test_attachment_is_sent_before_directory_and_duplicate_event_is_suppressed(tmp_path):
    store = IndexStore(tmp_path / "rag.sqlite3")
    sent = []
    rag = attachment_rag(store)
    client = SimpleNamespace(upload_markdown=lambda name, text: "file-key",
        reply_file=lambda mid, key: sent.append(("file", key)),
        reply_text=lambda mid, text: sent.append(("text", text)))
    try:
        assert handle_event(event(), rag, client, "verify") == {"status": "ok"}
        assert handle_event(event(), rag, client, "verify") == {"status": "duplicate"}
        assert sent == [("file", "file-key"), ("text", "目录：原因、对策")]
    finally:
        store.close()


def test_directory_failure_after_file_does_not_release_claim(tmp_path):
    store = IndexStore(tmp_path / "rag.sqlite3")
    files = []
    def fail(*args):
        raise FeishuReplyNotSentError("not sent")
    rag = attachment_rag(store)
    client = SimpleNamespace(upload_markdown=lambda *args: "key",
        reply_file=lambda *args: files.append(args), reply_text=fail)
    try:
        with pytest.raises(FeishuReplyNotSentError):
            handle_event(event(), rag, client, "verify")
        assert handle_event(event(), rag, client, "verify") == {"status": "duplicate"}
        assert len(files) == 1
    finally:
        store.close()


def test_failed_upload_releases_claim_without_posting(tmp_path):
    store = IndexStore(tmp_path / "rag.sqlite3")
    def fail(*args):
        raise FeishuAPIError("upload failed")
    rag = attachment_rag(store)
    client = SimpleNamespace(upload_markdown=fail)
    try:
        for _ in range(2):
            with pytest.raises(FeishuAPIError):
                handle_event(event(), rag, client, "verify")
    finally:
        store.close()


def test_source_deleted_during_upload_is_not_delivered(tmp_path):
    store = IndexStore(tmp_path / "rag.sqlite3")
    rag = attachment_rag(store)
    sent = []
    def upload(*args):
        store.apply_document_snapshot((), prune_prefix="feishu:test:", retained=())
        return "file-key"
    client = SimpleNamespace(upload_markdown=upload,
        reply_file=lambda *args: sent.append("file"),
        reply_text=lambda mid, text: sent.append(text))
    try:
        handle_event(event(), rag, client, "verify")
        assert "file" not in sent
        assert len(sent) == 1 and "更新" in sent[0]
    finally:
        store.close()
