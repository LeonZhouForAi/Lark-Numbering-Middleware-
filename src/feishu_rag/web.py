"""FastAPI Webhook：接收飞书机器人消息并返回 RAG 答案。"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import threading
import time
from dataclasses import replace
from typing import Any

from .network_answer import WebSearch, conversation_turn
from .attachment_parse import parse_attachment, validate_filename
from .attachment_tasks import ATTACHMENT_CONTROLS, AttachmentAnalysis, AttachmentAnswer, AttachmentWorkspace, wants_attachment
from .config import ConfigError, Settings
from .faq import FaqService
from .feishu_client import FeishuAPIError, FeishuClient, FeishuReplyNotSentError
from .llm import qa_client, DeepSeekClient, DeepSeekError
from .quality_lookup import quality_lookup
from .quality_learning import STEPS, study_answer, study_request
from .rag import RagAnswer, RagResponseError, RagService, UPDATING_ANSWER, is_knowledge_document_lookup
from .report_draft import investigation_input, parse_report_request
from .report_document import attachment_review_request, parse_document_request
from .retry import RetryPolicy
from .store import IndexStore

try:
    from fastapi import FastAPI, HTTPException, Request
except ImportError:  # pragma: no cover - 本地无 FastAPI 时核心逻辑仍可测试
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    Request = Any  # type: ignore[misc,assignment]


RATE_LIMIT_ANSWER = "请求过于频繁，请稍后再试。"
logger = logging.getLogger(__name__)
_PPT_REVIEW = re.compile(r"审核|审查|评审|(?:识别|检查|指出|找出|看看).{0,18}(?:问题|不足|缺陷)")
ATTACHMENT_HELP = (
    "附件资料助手：建议与我私聊，先上传附件，收到接收提示后，再发送需要生成的资料要求。"
    "可连续上传最多5份；单份50 MiB、本次总计100 MiB，提取文本合计不超过60000字符。\n"
    "支持PDF（最多60页）、DOCX、XLSX、PPTX（最多200页）、TXT/MD/CSV及PNG/JPG/WEBP文字OCR。"
    "旧版Office请另存为新格式；DWG不处理。图片仅识别文字，不能代替视觉检验。\n"
    "例：结合这些异常记录和已有经验，整理一份待验证的改善方案，列出缺失信息。\n"
    "普通问题直接查知识库；分析上传材料请明确说“分析附件”。附件仅用于当前用户、当前聊天的本次任务，不自动进入知识库。任务创建后24小时失效；"
    "发送“清空附件”或“结束本次任务”可清空。生成后再上传新附件会开始新任务。"
    "群聊中的回复仍对群成员可见，任务隔离不等于群消息保密。资料均为待人工核对草稿。"
)


_NOTICE_DELAYS = (5, 30, 60)
_IN_PROGRESS = set()
_PROGRESS_LOCK = threading.Lock()


class _Progress:
    """The timer sees only stage names, never chat text, model output or a SQLite connection."""

    def __init__(self, client, mid, phase):
        self.client, self.mid, self.phase = client, mid, phase
        self.delays = _NOTICE_DELAYS
        self.started = time.monotonic()
        self.done = threading.Event()
        self.worker = threading.Thread(target=self._notify, daemon=True)
        self.worker.start()

    def _notify(self):
        for delay in self.delays:
            if self.done.wait(max(0, self.started + delay - time.monotonic())):
                return
            text = f"【进度】{self.phase}，请勿重复提交。"
            if delay >= 30:
                text = f"【进度】已等待 {delay} 秒，{self.phase}，结果会回复到本条消息。"
            try:
                self.client.reply_text(self.mid, text)
            except Exception as exc:
                logger.warning("progress_failed error_type=%s", type(exc).__name__)

    def stop(self):
        self.done.set()
        self.worker.join()
        elapsed = time.monotonic() - self.started
        if elapsed >= 5:
            logger.info("slow_task phase=%s elapsed_ms=%d", self.phase, elapsed * 1000)


def _fulltext_is_current(answer: Any, store: Any, workspace=None, actor=None, chat=None) -> bool:
    case_token = getattr(answer, "case_token", "")
    if case_token and not (workspace and workspace.pending_case(actor, chat, case_token)):
        return False
    if getattr(answer, "docx", None) is not None or getattr(answer, "pptx", None) is not None:
        revision = getattr(answer, "knowledge_revision", None)
        report_task = getattr(answer, "report_task_id", "")
        return bool(type(revision) is int and store is not None and store.knowledge_revision() == revision
                    and (not report_task or (workspace and workspace.task_snapshot_valid(
                        actor, chat, report_task, getattr(answer, "report_task_revision", None)))))
    task_id = getattr(answer, "task_id", "")
    if task_id:
        revision = getattr(answer, "library_revision", None)
        return bool(workspace and workspace.task_snapshot_valid(
            actor, chat, task_id, getattr(answer, "task_revision", None)
        ) and (revision is None or store.knowledge_revision() == revision))
    source_id = getattr(answer, "document_source_id", "")
    if not source_id:
        revision = getattr(answer, "knowledge_revision", None)
        return getattr(answer, "markdown", None) is None and (
            revision is None or (store is not None and store.knowledge_revision() == revision))
    checker = getattr(store, "fulltext_snapshot_valid", None)
    return callable(checker) and checker(
        source_id, getattr(answer, "document_checksum", ""),
        getattr(answer, "knowledge_revision", None), getattr(answer, "document_scope", None),
    )


def verify_signature(timestamp: str, nonce: str, body: str, encrypt_key: str, signature: str) -> bool:
    if not encrypt_key:
        return False
    expected = hashlib.sha256((timestamp + nonce + encrypt_key + body).encode("utf-8")).hexdigest()
    return hmac.compare_digest(expected, signature)


def _message_text(message: dict[str, Any]) -> str | None:
    if message.get("message_type") != "text":
        return None
    try:
        content = json.loads(message.get("content", "{}"))
    except (TypeError, ValueError):
        return None
    text = content.get("text") if isinstance(content, dict) else None
    return text.strip() if isinstance(text, str) and text.strip() else None


def _message_attachment(message):
    kind = message.get("message_type")
    if kind not in {"file", "image"}:
        return None
    try:
        content = json.loads(message.get("content", "{}"))
    except (TypeError, ValueError):
        content = {}
    if not isinstance(content, dict):
        content = {}
    if kind == "image":
        return "图片.png", content.get("image_key"), "image"
    return content.get("file_name"), content.get("file_key"), "file"


def _attachment_answer(workspace, actor, chat, message_id, attachment, feishu):
    filename, key, kind = attachment
    try:
        validate_filename(filename)  # DWG/unsupported formats never reach download.
        if not isinstance(key, str) or not key:
            raise ValueError("附件信息不完整，请重新上传。")
        reserved = workspace.begin_upload(
            actor, chat, ppt_upload_id=message_id if filename.lower().endswith(".pptx") else None,
        )
        if reserved["file_count"] >= 5:
            raise ValueError("本次任务最多接收5个附件，请先清空或结束任务。")
        data = feishu.download_message_resource(message_id, key, kind)
        if reserved["total_size"] + len(data) > 100 * 1024 * 1024:
            raise ValueError("本次任务附件总量不得超过100 MiB。")
        digest = hashlib.sha256(data).hexdigest()
        cached = workspace.cached_material(actor, chat, digest)
        parsed = None if cached else parse_attachment(filename, data)
        snapshot = workspace.add_file(
            actor, chat, message_id, filename, digest,
            cached["text"] if cached else parsed.text,
            cached["warnings"] if cached else parsed.warnings, len(data),
            expected_task_id=reserved["id"],
        )
        warnings = cached["warnings"] if cached else parsed.warnings
        text = (f"本次任务已接收{snapshot['file_count']}份附件。仅供你在本聊天的本次任务使用，不自动入库。"
                "请继续上传，或发送“分析附件”等明确要求。普通提问直接查询知识库。任务24小时后失效；可发送“清空附件”。")
        if warnings:
            text += "\n转换提示：" + "；".join(warnings)
        return AttachmentAnswer(text, [], task_id=snapshot["id"], task_revision=snapshot["revision"])
    except ValueError as exc:
        return RagAnswer(str(exc), [])
    except FeishuAPIError:
        return RagAnswer("附件下载失败，未分析；请确认已发给本机器人并重新上传，或联系管理员检查应用权限。", [])


def _reply_to_deferred_review(workspace, rag, feishu, actor, chat, pending):
    if not pending:
        return
    task_id, revision = pending["task_id"], pending["ready_revision"]
    message_id = pending["review_id"]
    if revision == 0:
        current = workspace.active(actor, chat)
        if current and current["id"] == task_id:
            feishu.reply_text(message_id, "PPT 未能完成处理，未执行自动审核。请核对上传提示后重新上传。")
        return
    task = workspace.active(actor, chat)
    document = parse_document_request(pending["prompt"]) or attachment_review_request(pending["prompt"], task)
    if document and document.review and document.attachment:
        if not task or (task["id"], task["revision"]) != (task_id, revision):
            return
        progress = _Progress(feishu, message_id, "已读入附件，正在审核报告")
        try:
            answer = rag.answer_document(document, task=task)
        finally:
            progress.stop()
        if not workspace.task_snapshot_valid(actor, chat, task_id, revision):
            return
        if answer.docx and _fulltext_is_current(answer, rag.store, workspace, actor, chat):
            file_key = feishu.upload_docx(answer.filename, answer.docx)
            if not _fulltext_is_current(answer, rag.store, workspace, actor, chat):
                return
            updated = workspace.finish_word_report(actor, chat, task_id, revision)
            if updated is None or not _fulltext_is_current(replace(answer, report_task_revision=updated),
                                                          rag.store, workspace, actor, chat):
                return
            feishu.reply_file(message_id, file_key)
        elif answer.docx:
            return
        feishu.reply_text(message_id, answer.text)
        return
    progress = _Progress(feishu, message_id, "已读入附件，正在分析材料")
    try:
        answer = AttachmentAnalysis(workspace, rag).answer(
            actor, chat, pending["prompt"], message_id, expected_task=(task_id, revision),
        )
    finally:
        progress.stop()
    if (not answer or answer.task_id != task_id
            or not _fulltext_is_current(answer, rag.store, workspace, actor, chat)):
        return
    file_key = feishu.upload_markdown(answer.filename, answer.markdown) if answer.markdown is not None else None
    if not _fulltext_is_current(answer, rag.store, workspace, actor, chat):
        return
    if file_key:
        feishu.reply_file(message_id, file_key)
    feishu.reply_text(message_id, re.sub(r"<\s*at\b", "＜at", answer.text, flags=re.I))


def _actor_id(event: dict[str, Any]) -> str | None:
    sender = event.get("sender")
    if not isinstance(sender, dict):
        return None
    sender_id = sender.get("sender_id")
    if not isinstance(sender_id, dict):
        return None
    for key in ("open_id", "union_id", "user_id"):
        value = sender_id.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _case_input(workspace, actor, chat, token, question, rag):
    if rag._unsafe_report_text(question) or any(len(set(re.findall(
            rf"(?:^|[●•，,；;\n])\s*(?:{label})\s*[:：]\s*([^●•，,；;\n]+)", question))) > 1
            for label in ("机型|型号|产品型号", "料号", "批次号?")):
        workspace.drop_case(actor, chat, token)
        workspace.store.remember_quality_context(actor, chat, None)
        return RagAnswer("未暂存。请移除凭据或外链，不同型号或批次请分开发送。", [], "ambiguous")
    token, count = workspace.stage_case(actor, chat, token, question)
    workspace.store.remember_quality_context(actor, chat, ("", "report_case", token))
    preview = re.search(r"(?:不良现象|异常现象|异常描述|失效现象)\s*[:：]\s*([^●•；;\n]{1,50})", question)
    summary = "（" + preview[1].strip().replace("<", "＜") + "）" if preview else ""
    if count == 1:
        text = (f"已收到 1 份异常记录{summary}，仅限你在本聊天临时使用，最多保留15分钟。"
                "直接回复“生成8D报告”即可生成公司版 PPT，也可回复“生成8D Word报告”。"
                "切换话题或发送“清空附件”可结束暂存。")
    elif count:
        text = f"当前按接收顺序有 {count} 份异常记录，未合并。请回复“生成8D报告，选1”或指定其他序号。"
    else:
        text = "已有 3 份异常记录，本条未保存。请先指定序号，或将新记录和生成指令合并发送。"
    return RagAnswer(text, [], case_token=token)


def _case_report(workspace, actor, chat, token, document, rag):
    records = workspace.pending_case(actor, chat, token)
    if not records:
        return RagAnswer("没有可用的暂存记录，请重新发送本次异常情况。", [], "ambiguous")
    if not document.records and len(records) > 1:
        return RagAnswer(f"本次有 {len(records)}份异常记录，请按接收顺序选择，例如“生成8D报告，选2”。生成后本组暂存结束。", [], "ambiguous")
    index = int(document.records[1:]) if document.records else 1
    if not 1 <= index <= len(records):
        return RagAnswer(f"仅有 {len(records)} 份记录，请核对序号。", [], "ambiguous")
    request = replace(document, records=records[index-1])
    return replace(rag.answer_document(request), case_token=token)


def handle_event(
    payload: dict[str, Any],
    rag: RagService,
    feishu: FeishuClient,
    verification_token: str,
    *,
    overloaded: bool = False,
) -> dict[str, str]:
    if payload.get("type") == "url_verification":
        if payload.get("token") != verification_token:
            raise PermissionError("飞书 URL verification token 不匹配")
        challenge = payload.get("challenge")
        if not isinstance(challenge, str) or not challenge:
            raise ValueError("缺少 challenge")
        return {"challenge": challenge}

    if payload.get("header", {}).get("event_type") != "im.message.receive_v1":
        return {"status": "ignored"}
    event = payload.get("event", {})
    if event.get("sender", {}).get("sender_type") == "app":
        return {"status": "ignored"}
    message = event.get("message", {})
    question = _message_text(message)
    attachment = _message_attachment(message)
    if not question and attachment is None:
        return {"status": "ignored"}
    message_id = message.get("message_id")
    if not isinstance(message_id, str) or not message_id:
        raise ValueError("飞书消息缺少 message_id")
    store = getattr(rag, "store", None)
    claim_message_lease = getattr(store, "claim_message_lease", None)
    claim_message_state = getattr(store, "claim_message_state", None)
    claim_message = getattr(store, "claim_message", None)
    complete_message = getattr(store, "complete_message", None)
    release_message = getattr(store, "release_message", None)
    begin_message_reply = getattr(store, "begin_message_reply", None)
    claimed = False
    owner_token: str | None = None
    token_fenced = False
    if callable(claim_message_lease):
        if not all(
            callable(operation)
            for operation in (
                begin_message_reply,
                complete_message,
                release_message,
            )
        ):
            raise RuntimeError("message lease requires ownership and finalization operations")
        claim_state, owner_token = claim_message_lease(message_id)
        if claim_state == "completed":
            return {"status": "duplicate"}
        if claim_state == "in_progress":
            return {"status": "in_progress"}
        if claim_state != "claimed" or owner_token is None:
            raise RuntimeError("invalid message claim lease")
        claimed = True
        token_fenced = True
    elif callable(claim_message_state):
        claim_state = claim_message_state(message_id)
        if claim_state == "completed":
            return {"status": "duplicate"}
        if claim_state == "in_progress":
            return {"status": "in_progress"}
        if claim_state != "claimed":
            raise RuntimeError("invalid message claim state")
        claimed = True
    elif callable(claim_message):
        if not claim_message(message_id):
            return {"status": "duplicate"}
        claimed = True

    def release_owned_claim() -> None:
        if not claimed or not callable(release_message):
            return
        if token_fenced:
            release_message(message_id, token=owner_token)
        else:
            release_message(message_id)

    def complete_owned_claim() -> None:
        if not claimed or not callable(complete_message):
            return
        if token_fenced:
            complete_message(message_id, token=owner_token)
        else:
            complete_message(message_id)

    per_minute = getattr(rag, "rate_limit_per_minute", 0)
    per_day = getattr(rag, "rate_limit_per_day", 0)
    status = "ok"
    answer = None
    file_key = None
    actor_id = _actor_id(event)
    chat_id = message.get("chat_id")
    workspace = None
    ppt_upload = False
    ppt_review = None
    progress = request_key = None
    try:
        allowed = not overloaded
        if overloaded:
            status = "busy"
            answer_text = "当前处理队列已满，这条请求未进入处理。请稍后重新发送。"
        trusted_control = (question in ATTACHMENT_CONTROLS and actor_id
                           and isinstance(chat_id, str) and chat_id.strip())
        if (allowed and (per_minute or per_day) and not trusted_control
                and not (attachment is not None and actor_id is None)):
            if actor_id is None:
                raise ValueError("missing actor_id")
            claim_rate_limit = getattr(store, "claim_rate_limit", None)
            if not callable(claim_rate_limit):
                raise RuntimeError("rate limiting requires a persistent store")
            allowed = claim_rate_limit(actor_id, per_minute, per_day)
            if not allowed:
                answer_text = RATE_LIMIT_ANSWER
                status = "rate_limited"
        if allowed and actor_id and isinstance(chat_id, str) and chat_id.strip() and not trusted_control:
            if question and len(question) <= getattr(rag, "question_max_chars", 2000):
                key = hashlib.sha256(json.dumps([actor_id, chat_id, question]).encode()).digest()
                with _PROGRESS_LOCK:
                    if key in _IN_PROGRESS:
                        allowed = False
                        answer_text = "上一条相同请求仍在处理，结果将回复到原消息，本次未重复执行。"
                    else:
                        _IN_PROGRESS.add(key)
                        request_key = key
            if allowed and (request_key or attachment):
                phase = "正在读取附件" if attachment else "正在检索并核对资料"
                progress = _Progress(feishu, message_id, phase)
        if allowed:
            valid_question = bool(question and len(question) <= getattr(rag, "question_max_chars", 2000))
            document = (parse_document_request(question)
                        if valid_question else None)
            if progress and (document or _PPT_REVIEW.search(question or "")):
                progress.phase = "正在整理报告" if document and not document.review else "正在核对报告及证据"
            quality = None
            lookup_question = question
            study = None
            use_attachment = False
            staging = following = False
            token = ""
            if valid_question and actor_id and isinstance(chat_id, str) and chat_id.strip() and isinstance(store, IndexStore):
                previous = store.quality_context(actor_id, chat_id)
                study = study_request(question, previous) if attachment is None else None
                use_attachment = wants_attachment(question, previous)
                token = previous[2] if previous and previous[1] == "report_case" else ""
                staging = (not document and not use_attachment and not study and investigation_input(question))
                following = (document and document.eight_d and not document.attachment
                             and ((token and not document.records) or re.fullmatch(r"选\d{1,3}", document.records)))
                if token and not (staging or following):
                    AttachmentWorkspace(store).drop_case(actor_id, chat_id, token)
                    store.remember_quality_context(actor_id, chat_id, None)
                    previous = ()
                if study is not None:
                    store.remember_quality_context(actor_id, chat_id, ("", "learning", str(study.day)) if 0 <= study.day <= len(STEPS) else previous)
                elif question in ATTACHMENT_CONTROLS:
                    store.remember_quality_context(actor_id, chat_id, None)
                elif use_attachment or (document and document.attachment):
                    store.remember_quality_context(actor_id, chat_id, ("", "attachment", ""))
                elif not staging and not following:
                    quality = rag.lookup_topic(question, previous) if isinstance(rag, RagService) else quality_lookup(question, previous)
                    state = quality
                    if not (quality or document) and isinstance(rag, RagService) and rag.web_search:
                        lookup_question, state = conversation_turn(question, previous)
                    if state or previous:
                        store.remember_quality_context(actor_id, chat_id, state)
            if staging or following:
                workspace = AttachmentWorkspace(store)
                if staging:
                    answer = _case_input(workspace, actor_id, chat_id, token, question, rag)
                else:
                    answer = _case_report(workspace, actor_id, chat_id, token, document, rag)
            elif study is not None:
                answer = study_answer(rag, study)
            elif question == "附件怎么用":
                answer = RagAnswer(ATTACHMENT_HELP, [])
            elif document is not None and document.attachment:
                if actor_id and isinstance(chat_id, str) and chat_id.strip() and isinstance(store, IndexStore):
                    workspace = AttachmentWorkspace(store)
                if document.review and workspace:
                    ppt_review = workspace.defer_ppt_review(actor_id, chat_id, message_id, question)
                if ppt_review:
                    answer = RagAnswer("PPT 正在处理，完成后会自动审核并回复这条消息。" if ppt_review == "queued"
                                       else "这份 PPT 已有审核请求排队，处理完成后会回复原请求。", [])
                else:
                    task = workspace.active(actor_id, chat_id) if workspace else None
                    answer = rag.answer_document(document, task=task)
            elif document is not None:
                answer = rag.answer(question)
            elif (question and len(question) <= getattr(rag, "question_max_chars", 2000)
                    and parse_report_request(question) is not None):
                answer = rag.answer(question)
            elif (valid_question and not attachment and isinstance(rag, RagService)
                  and (named_document := rag.answer_named_document(question)) is not None):
                answer = named_document
            elif quality is not None:
                answer = rag.answer_quality_lookup(quality)
            elif question and len(question) <= getattr(rag, "question_max_chars", 2000) and is_knowledge_document_lookup(question):
                answer = rag.answer(question)
            elif attachment is not None or use_attachment:
                if not actor_id or not isinstance(chat_id, str) or not chat_id.strip() or not isinstance(store, IndexStore):
                    answer = RagAnswer("未取得可靠的用户身份或聊天标识，无法建立附件任务；请在飞书与本机器人私聊重试。", [])
                else:
                    workspace = AttachmentWorkspace(store)
                    if attachment is not None:
                        ppt_upload = isinstance(attachment[0], str) and attachment[0].lower().endswith(".pptx")
                        answer = _attachment_answer(workspace, actor_id, chat_id, message_id, attachment, feishu)
                        if isinstance(answer, AttachmentAnswer):
                            store.remember_quality_context(actor_id, chat_id, ("", "attachment", ""))
                    elif len(question) > getattr(rag, "question_max_chars", 2000):
                        answer = RagAnswer("要求过长，请缩短问题后重试；附件无需重复粘贴。", [])
                    else:
                        if _PPT_REVIEW.search(question):
                            ppt_review = workspace.defer_ppt_review(actor_id, chat_id, message_id, question)
                        if ppt_review:
                            answer = RagAnswer("PPT 正在处理，完成后会自动审核并回复这条消息。" if ppt_review == "queued"
                                               else "这份 PPT 已有审核请求排队，处理完成后会回复原请求。", [])
                        else:
                            task = workspace.active(actor_id, chat_id)
                            review = attachment_review_request(question, task)
                            if review:
                                answer = rag.answer_document(review, task=task)
                            else:
                                answer = AttachmentAnalysis(workspace, rag).answer(actor_id, chat_id, question, message_id)
            if answer is None:
                answer = rag.answer(lookup_question)
            answer_text = answer.text
        image_key = None
        lesson_image = getattr(answer, "lesson_image", None)
        if lesson_image and _fulltext_is_current(answer, store, workspace, actor_id, chat_id):
            try:
                image_key = feishu.upload_lesson_image(lesson_image)
            except FeishuAPIError:
                answer_text += "\n辅助图上传未获飞书确认。"
        markdown = getattr(answer, "markdown", None)
        docx = getattr(answer, "docx", None)
        pptx = getattr(answer, "pptx", None)
        report_file = docx is not None or pptx is not None
        if progress and (report_file or markdown is not None):
            progress.phase = "正在上传回件"
        if report_file and _fulltext_is_current(answer, store, workspace, actor_id, chat_id):
            try:
                if pptx is not None:
                    file_key = feishu.upload_pptx(answer.filename, pptx)
                else:
                    file_key = feishu.upload_docx(answer.filename, docx)
            except FeishuAPIError:
                answer_text = ("PPT" if pptx is not None else "Word") + " 报告生成成功，但飞书未确认附件上传，本次未完成交付。请稍后重试。"
        elif markdown is not None:
            file_key = feishu.upload_markdown(getattr(answer, "filename", "document.md"), markdown)
        if not _fulltext_is_current(answer, store, workspace, actor_id, chat_id):
            file_key, image_key, answer_text = None, None, UPDATING_ANSWER
    except (DeepSeekError, RagResponseError) as exc:
        logger.warning("answer_unavailable error_type=%s", type(exc).__name__)
        answer_text = ("模型返回的回答未通过核对，请补充查询条件后重试。" if isinstance(exc, RagResponseError)
                       else "模型服务暂时未能完成回答，请稍后重试。查文件可直接发送文件名或清单名称。")
        answer = file_key = image_key = None
        report_file = False
    except Exception:
        release_owned_claim()
        raise
    finally:
        if progress:
            progress.stop()
        if request_key:
            with _PROGRESS_LOCK:
                _IN_PROGRESS.discard(request_key)
    # 回复前用单条 CAS 将租约原子封口；replying 不再允许过期接管。
    # 进程若在封口后崩溃会少回复，但不会让另一工作器重复发送。
    if token_fenced and not begin_message_reply(message_id, owner_token):
        return {"status": "superseded"}
    reply_started = False
    try:
        if not _fulltext_is_current(answer, store, workspace, actor_id, chat_id):
            file_key, image_key, answer_text = None, None, UPDATING_ANSWER
        if file_key is not None and report_file and answer.case_token:
            if not workspace.drop_case(actor_id, chat_id, answer.case_token):
                file_key, answer_text = None, UPDATING_ANSWER
        if file_key is not None and report_file and answer.report_task_id:
            updated = workspace.finish_word_report(actor_id, chat_id, answer.report_task_id, answer.report_task_revision)
            if updated is None or not _fulltext_is_current(
                replace(answer, report_task_revision=updated), store, workspace, actor_id, chat_id,
            ):
                file_key, answer_text = None, UPDATING_ANSWER
        if file_key is not None:
            feishu.reply_file(message_id, file_key)
            reply_started = True
        if isinstance(answer, AttachmentAnswer):
            # Model/upload text is data, not permission to notify chat members.
            answer_text = re.sub(r"<\s*at\b", "＜at", answer_text, flags=re.I)
        if image_key:
            feishu.reply_illustrated_lesson(message_id, answer_text, image_key)
        else:
            feishu.reply_text(message_id, answer_text)
    except FeishuReplyNotSentError:
        if reply_started:
            complete_owned_claim()
        else:
            release_owned_claim()
        raise
    except Exception:
        complete_owned_claim()
        raise
    complete_owned_claim()
    if ppt_upload or ppt_review == "queued":
        try:
            pending = workspace.advance_ppt_review(
                actor_id, chat_id, upload_id=message_id if ppt_upload else None,
                review_id=None if ppt_upload else message_id,
                revision=getattr(answer, "task_revision", None),
            )
            _reply_to_deferred_review(workspace, rag, feishu, actor_id, chat_id, pending)
        except Exception as exc:
            logger.warning("deferred_ppt_review_failed error_type=%s", type(exc).__name__)
    return {"status": status}


def create_app(
    settings: Settings | None = None,
    rag: RagService | None = None,
    feishu: FeishuClient | None = None,
):
    if FastAPI is None:
        raise RuntimeError("运行 Web 服务需要安装 fastapi")
    app = FastAPI(title="Feishu RAG Bot")
    configured_error: ConfigError | None = None
    if rag is None or feishu is None:
        try:
            settings = settings or Settings.from_env()
            store = IndexStore(settings.rag_db_path)
            retry_policy = RetryPolicy(
                max_attempts=settings.api_retry_max_attempts,
                base_delay=settings.api_retry_base_delay,
            )
            llm = DeepSeekClient(
                settings.deepseek_api_key,
                settings.deepseek_base_url,
                settings.deepseek_model,
                retry_policy=retry_policy,
                usage_sink=store,
            )
            faq_service = FaqService(
                store,
                settings.rag_faq_enabled,
                settings.rag_faq_promotion_count,
                settings.rag_faq_window_days,
                settings.rag_faq_min_text_similarity,
                settings.rag_faq_min_source_overlap,
            )
            rag = rag or RagService(
                store,
                llm,
                qa_llm=qa_client(settings, store, retry_policy),
                web_search=WebSearch.from_settings(settings),
                top_k=settings.rag_top_k,
                min_relevance=settings.rag_min_relevance,
                question_max_chars=settings.rag_question_max_chars,
                rate_limit_per_minute=settings.rag_rate_limit_per_minute,
                rate_limit_per_day=settings.rag_rate_limit_per_day,
                faq_service=faq_service,
            )
            feishu = feishu or FeishuClient(
                settings.feishu_app_id,
                settings.feishu_app_secret,
                retry_policy=retry_policy,
            )
        except ConfigError as exc:
            configured_error = exc
    verification_token = settings.feishu_verification_token if settings else ""
    encrypt_key = settings.feishu_encrypt_key if settings else ""

    @app.get("/healthz")
    async def healthz():
        if configured_error:
            raise HTTPException(status_code=503, detail="服务配置不完整")
        return {"status": "ok"}

    @app.post("/webhook/feishu")
    async def feishu_webhook(request: Request):
        body = await request.body()
        timestamp = request.headers.get("x-lark-request-timestamp", "")
        nonce = request.headers.get("x-lark-request-nonce", "")
        signature = request.headers.get("x-lark-signature", "")
        if not verify_signature(timestamp, nonce, body.decode("utf-8"), encrypt_key, signature):
            raise HTTPException(status_code=403, detail="签名校验失败")
        try:
            payload = json.loads(body.decode("utf-8"))
            result = handle_event(payload, rag, feishu, verification_token)  # type: ignore[arg-type]
            if result.get("status") == "in_progress":
                raise HTTPException(status_code=503, detail="消息仍在处理中")
            return result
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="请求内容无效") from exc

    return app


if FastAPI is not None:
    try:
        app = create_app()
    except Exception:  # 配置缺失时仍让容器能启动并由 /healthz 报 503
        app = FastAPI(title="Feishu RAG Bot")

        @app.get("/healthz")
        async def unavailable_healthz():
            raise HTTPException(status_code=503, detail="服务配置不完整")
else:  # pragma: no cover
    app = None
