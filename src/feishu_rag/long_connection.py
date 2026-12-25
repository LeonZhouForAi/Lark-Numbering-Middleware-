"""通过飞书长连接接收机器人消息，无需公网 Webhook。"""

from __future__ import annotations

import asyncio
import http
import json
import logging
import re
import time
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from weakref import WeakValueDictionary

from lark_oapi.core.const import UTF_8
from lark_oapi.core.json import JSON as LarkJSON
from lark_oapi.ws.client import Client as LarkWsClient
from lark_oapi.ws.client import _get_by_key
from lark_oapi.ws.const import (
    HEADER_BIZ_RT,
    HEADER_MESSAGE_ID,
    HEADER_SEQ,
    HEADER_SUM,
    HEADER_TRACE_ID,
    HEADER_TYPE,
)
from lark_oapi.ws.enum import MessageType
from lark_oapi.ws.model import Response
from lark_oapi.ws.pb.pbbp2_pb2 import Frame

from .network_answer import WebSearch
from .attachment_tasks import ATTACHMENT_CONTROLS
from .config import Settings
from .faq import FaqService
from .feishu_client import FeishuClient
from .llm import qa_client, DeepSeekClient
from .logging_utils import configure_logging
from .quality_learning import study_request
from .quality_lookup import quality_lookup
from .rag import RagService, is_knowledge_document_lookup
from .report_document import parse_document_request
from .retry import RetryPolicy
from .store import IndexStore
from .web import _actor_id, _message_text, handle_event


logger = logging.getLogger(__name__)
_QUEUE_NOTICE_SECONDS = 5

ResourceFactory = Callable[[], tuple[IndexStore, RagService]]


class MessageProcessingError(RuntimeError):
    """消息处理失败；异常文本不得包含员工问题或凭据。"""


def _is_lookup(message: dict) -> bool:
    text = _message_text(message)
    if not text or len(text) > 180 or parse_document_request(text):
        return False
    study = study_request(text)
    if study:
        return study.day == 0
    return bool(
        text == "附件怎么用"
        or text in ATTACHMENT_CONTROLS
        or quality_lookup(text)
        or is_knowledge_document_lookup(text)
        or re.fullmatch(r"HBW(?:-[A-Z0-9]+)+-\d{3}(?:\s+[^，。；：？?\n]+)?", text, re.I)
    )


def _envelope(payload: bytes) -> dict:
    # Only use the envelope to schedule work. The SDK still dispatches the original bytes.
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or data.get("schema") != "2.0":
        return {}
    if not isinstance(data.get("header"), dict) or not isinstance(data.get("event"), dict):
        return {}
    return data


class AckAfterProcessingClient(LarkWsClient):
    """在工作线程完成事件处理后才向飞书确认消息。

    此适配器集中依赖 ``lark-oapi==1.7.3`` 的私有长连接契约。升级 SDK
    前必须重新核对 ``Client._handle_data_frame``；项目不会修改 site-packages。
    """

    def __init__(
        self,
        *args: Any,
        worker_threads: int,
        max_pending_messages: int,
        busy_handler: Callable[[dict], None] | None = None,
        queue_notice: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._message_executor = ThreadPoolExecutor(max_workers=worker_threads)
        self._lookup_executor = ThreadPoolExecutor(max_workers=1)
        self._capacity = max_pending_messages
        self._worker_limit = max(1, worker_threads - 1)
        self._regular_capacity = max_pending_messages - int(max_pending_messages > worker_threads)
        self._actor_slots: WeakValueDictionary[str, asyncio.Semaphore] = WeakValueDictionary()
        self._inflight: dict[object, asyncio.Task] = {}
        self._busy_handler = busy_handler
        self._queue_notice = queue_notice
        self._notifying = False

    async def _process(self, payload: bytes, actor: str | None, lane: str, envelope: dict) -> http.HTTPStatus:
        queued_at = time.monotonic()
        loop = asyncio.get_running_loop()
        gate = threading.Lock()
        started = False
        timer = None

        def notify():
            with gate:
                if not started:
                    try:
                        self._queue_notice(mid)
                    except Exception as exc:
                        logger.warning("queue_notice_failed error_type=%s", type(exc).__name__)

        if lane != "busy" and actor and self._queue_notice:
            message = envelope["event"].get("message")
            mid = message.get("message_id") if isinstance(message, dict) else None
            if isinstance(mid, str) and mid and message.get("message_type") in {"text", "file", "image"}:
                timer = loop.call_later(_QUEUE_NOTICE_SECONDS, loop.run_in_executor, None, notify)

        def handle():
            nonlocal started
            with gate:
                started = True
            wait_ms = int((time.monotonic() - queued_at) * 1000)
            if wait_ms >= 1000:
                logger.info("message_wait lane=%s wait_ms=%d", lane, wait_ms)
            if lane == "busy":
                self._busy_handler(envelope)
            else:
                self._event_handler._do_without_validation(payload)

        try:
            if lane != "regular":
                await loop.run_in_executor(self._lookup_executor, handle)
            elif actor:
                # Await before submitting: one sender cannot fill every regular worker.
                slots = self._actor_slots.setdefault(actor, asyncio.Semaphore(self._worker_limit))
                async with slots:
                    await loop.run_in_executor(self._message_executor, handle)
            else:
                await loop.run_in_executor(self._message_executor, handle)
        except Exception as exc:
            logger.warning("message_handler_failed lane=%s error_type=%s", lane, type(exc).__name__)
            return http.HTTPStatus.INTERNAL_SERVER_ERROR
        finally:
            if timer:
                timer.cancel()
        return http.HTTPStatus.OK

    async def _dispatch(self, payload: bytes) -> http.HTTPStatus:
        envelope = _envelope(payload)
        event_type = envelope.get("header", {}).get("event_type")
        # Only skip ancillary IM notifications. Malformed frames and message events still go through the SDK.
        if (isinstance(event_type, str) and event_type.startswith("im.")
                and not event_type.startswith("im.message.receive") and "message" not in envelope["event"]):
            kind = "read" if event_type == "im.message.message_read_v1" else "other"
            logger.info("notification_ignored kind=%s", kind)
            return http.HTTPStatus.OK
        event = envelope.get("event", {}) if event_type == "im.message.receive_v1" else {}
        message = event.get("message")
        if not isinstance(message, dict):
            message = {}
        mid = message.get("message_id")
        key = mid if isinstance(mid, str) and mid else object()
        if key in self._inflight:
            logger.info("message_redelivery_joined")
            return await asyncio.shield(self._inflight[key])

        actor = _actor_id(event)
        pending = len(self._inflight) - int(self._notifying)
        # Share normal threads when idle. Under contention leave a lane for local lookups.
        lane = "lookup" if pending >= self._worker_limit and _is_lookup(message) else "regular"
        limit = self._capacity if lane == "lookup" else self._regular_capacity
        if pending >= limit:
            logger.warning("message_queue_full lane=%s pending=%d", lane, pending)
            if not self._busy_handler or self._notifying or not actor or not isinstance(key, str):
                return http.HTTPStatus.SERVICE_UNAVAILABLE
            lane = "busy"
            self._notifying = True

        # The event loop owns this map. A cancelled ACK waiter must not free a live job's slot.
        task = asyncio.create_task(self._process(payload, actor, lane, envelope))
        self._inflight[key] = task

        def finished(_):
            self._inflight.pop(key, None)
            if lane == "busy":
                self._notifying = False

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _handle_data_frame(self, frame: Frame) -> None:
        headers = frame.headers
        message_type = MessageType(_get_by_key(headers, HEADER_TYPE))
        if message_type != MessageType.EVENT:
            await super()._handle_data_frame(frame)
            return

        message_id = _get_by_key(headers, HEADER_MESSAGE_ID)
        _get_by_key(headers, HEADER_TRACE_ID)
        part_count = int(_get_by_key(headers, HEADER_SUM))
        sequence = int(_get_by_key(headers, HEADER_SEQ))

        payload = frame.payload
        if part_count > 1:
            payload = self._combine(message_id, part_count, sequence, payload)
            if payload is None:
                return

        started_at = int(round(time.time() * 1000))
        response = Response(code=await self._dispatch(payload))

        completed_at = int(round(time.time() * 1000))
        biz_runtime = headers.add()
        biz_runtime.key = HEADER_BIZ_RT
        biz_runtime.value = str(completed_at - started_at)

        # Event ACKs intentionally contain only the status code. Handler return values
        # can include employee input and must never be reflected into the wire payload.
        frame.payload = LarkJSON.marshal(response).encode(UTF_8)
        await self._write_message(frame.SerializeToString())

    def shutdown(self) -> None:
        """等待所有已接收事件结束并关闭适配器线程池。"""
        self._message_executor.shutdown(wait=True, cancel_futures=False)
        self._lookup_executor.shutdown(wait=True, cancel_futures=False)


def handle_message_event(event: Mapping[str, Any], rag: RagService, feishu: FeishuClient) -> dict[str, str]:
    """适配 SDK 长连接事件到既有的消息处理逻辑。"""
    return handle_event(
        {"header": {"event_type": "im.message.receive_v1"}, "event": dict(event)},
        rag,
        feishu,
        verification_token="",
    )


def _safe_handle_message(event: Mapping[str, Any], rag: RagService, feishu: FeishuClient) -> dict[str, str]:
    try:
        return handle_message_event(event, rag, feishu)
    except Exception as exc:
        logger.warning("message_handler_failed error_type=%s", type(exc).__name__)
        return {"status": "error"}


def _create_message_resources(
    settings: Settings,
) -> tuple[IndexStore, RagService]:
    store = IndexStore(settings.rag_db_path)
    try:
        retry_policy = RetryPolicy(
            max_attempts=settings.api_retry_max_attempts,
            base_delay=settings.api_retry_base_delay,
        )
        rag = RagService(
            store,
            DeepSeekClient(
                settings.deepseek_api_key,
                settings.deepseek_base_url,
                settings.deepseek_model,
                retry_policy=retry_policy,
                usage_sink=store,
            ),
            qa_llm=qa_client(settings, store, retry_policy),
            web_search=WebSearch.from_settings(settings),
            top_k=settings.rag_top_k,
            min_relevance=settings.rag_min_relevance,
            question_max_chars=settings.rag_question_max_chars,
            rate_limit_per_minute=settings.rag_rate_limit_per_minute,
            rate_limit_per_day=settings.rag_rate_limit_per_day,
            faq_service=FaqService(
                store,
                settings.rag_faq_enabled,
                settings.rag_faq_promotion_count,
                settings.rag_faq_window_days,
                settings.rag_faq_min_text_similarity,
                settings.rag_faq_min_source_overlap,
            ),
        )
        return store, rag
    except Exception:
        store.close()
        raise


def _handle_marshaled_message(
    raw_message: str,
    resource_factory: ResourceFactory,
    feishu: FeishuClient,
) -> None:
    store: IndexStore | None = None
    try:
        raw = json.loads(raw_message)
        event = raw.get("event", raw) if isinstance(raw, dict) else {}
        store, rag = resource_factory()
        result = _safe_handle_message(event, rag, feishu)
        if result.get("status") in {"error", "in_progress"}:
            raise MessageProcessingError("message processing failed")
    except MessageProcessingError:
        raise
    except Exception as exc:
        logger.warning("message_handler_failed error_type=%s", type(exc).__name__)
        raise MessageProcessingError("message processing failed") from None
    finally:
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                logger.warning(
                    "message_store_close_failed error_type=%s", type(exc).__name__
                )


def run() -> None:
    """建立并保持飞书长连接。"""
    import lark_oapi as lark

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    feishu = FeishuClient(
        settings.feishu_app_id,
        settings.feishu_app_secret,
        retry_policy=RetryPolicy(
            max_attempts=settings.api_retry_max_attempts,
            base_delay=settings.api_retry_base_delay,
        ),
    )

    def resource_factory() -> tuple[IndexStore, RagService]:
        return _create_message_resources(settings)

    def on_message(data: Any) -> None:
        try:
            raw_message = lark.JSON.marshal(data)
        except Exception as exc:
            logger.warning(
                "message_handler_failed phase=marshal error_type=%s",
                type(exc).__name__,
            )
            raise MessageProcessingError("message processing failed") from None
        _handle_marshaled_message(raw_message, resource_factory, feishu)

    def notify_busy(envelope: dict) -> None:
        store, rag = resource_factory()
        try:
            result = handle_event(envelope, rag, feishu, verification_token="", overloaded=True)
            if result.get("status") == "in_progress":
                raise MessageProcessingError("message still in progress")
        finally:
            store.close()

    event_handler = lark.EventDispatcherHandler.builder("", "").register_p2_im_message_receive_v1(on_message).build()
    client = AckAfterProcessingClient(
        settings.feishu_app_id,
        settings.feishu_app_secret,
        event_handler=event_handler,
        worker_threads=settings.rag_worker_threads,
        max_pending_messages=settings.rag_max_pending_messages,
        busy_handler=notify_busy,
        queue_notice=lambda mid: feishu.reply_text(mid, "【进度】请求已排队，将按原消息回复，请勿重复提交。"),
    )
    try:
        client.start()
    finally:
        client.shutdown()


if __name__ == "__main__":
    run()
