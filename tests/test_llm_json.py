from __future__ import annotations

import inspect

import pytest

from feishu_rag.llm import DeepSeekClient, DeepSeekError


class FakeTransport:
    def __init__(self, body: bytes = b'{"choices":[{"message":{"content":"{\\"groups\\": []}"}}]}', status: int = 200) -> None:
        self.body = body
        self.status = status
        self.payload: dict[str, object] = {}

    def __call__(self, url, headers, payload, timeout):
        self.payload = payload
        return self.status, self.body


def test_complete_json_requests_json_object_and_parses_response() -> None:
    transport = FakeTransport()
    client = DeepSeekClient("secret", transport=transport)

    result = client.complete_json("system", "user")

    assert result == {"groups": []}
    assert transport.payload["response_format"] == {"type": "json_object"}
    assert transport.payload["temperature"] == 0
    assert transport.payload["thinking"] == {"type": "disabled"}


def test_complete_json_accepts_keyword_only_purpose_defaulting_to_chunking() -> None:
    client = DeepSeekClient("secret", transport=FakeTransport())

    assert client.complete_json("system", "user", purpose="answer") == {"groups": []}
    parameter = inspect.signature(DeepSeekClient.complete_json).parameters["purpose"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default == "chunking"


def test_complete_json_rejects_invalid_json() -> None:
    client = DeepSeekClient("secret", transport=FakeTransport(b"not-json"))

    with pytest.raises(DeepSeekError, match="无法解析"):
        client.complete_json("system", "user")


@pytest.mark.parametrize("finish", [b'"finish_reason":"length",', b'"finish_reason":"content_filter",', b''])
def test_document_report_cannot_accept_unconfirmed_completion_even_if_json_parses(finish) -> None:
    body = b'{"choices":[{' + finish + b'"message":{"content":"{\\\"sections\\\":{}}"}}]}'
    client = DeepSeekClient("secret", transport=lambda *args: (200, body))
    with pytest.raises(DeepSeekError, match="未确认完整结束"):
        client.complete_json("system", "user", purpose="document_report")


def test_document_report_accepts_transport_stop() -> None:
    body = b'{"choices":[{"finish_reason":"stop","message":{"content":"{\\\"sections\\\":{}}"}}]}'
    client = DeepSeekClient("secret", transport=lambda *args: (200, body))
    assert client.complete_json("system", "user", purpose="document_report") == {"sections": {}}


def test_attachment_json_token_budget_is_explicit_and_bounded():
    transport = FakeTransport()
    client = DeepSeekClient("secret", transport=transport)
    client.complete_json("system", "user", purpose="attachment_analysis", max_tokens=5000)
    assert transport.payload["max_tokens"] == 5000
    for value in (True, 0, -1, 8001, 1.5):
        with pytest.raises((ValueError, DeepSeekError)):
            client.complete_json("system", "user", max_tokens=value)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_complete_json_preserves_http_error_categories(status: int) -> None:
    client = DeepSeekClient("secret", transport=FakeTransport(b"{}", status=status))

    with pytest.raises(DeepSeekError):
        client.complete_json("system", "user")

def test_m4_stream_uses_medium_and_only_final_content():
    from feishu_rag.llm import _stream_completion
    lines = [
        b'data: {"model":"MiniMax-M4","choices":[{"delta":{"reasoning_content":"not user text"}}]}',
        b'data: {"choices":[{"delta":{"content":"{\\"ok\\":true}"},"finish_reason":"stop"}]}',
        b'data: {"choices":[],"usage":{"total_tokens":12}}',
        b'data: [DONE]',
    ]
    transport = FakeTransport(_stream_completion(lines))
    client = DeepSeekClient("dummy", "https://api.minimax.cn/v1", "MiniMax-M4", transport=transport)
    assert client.complete_json("test", "test") == {"ok": True}
    assert transport.payload["reasoning_effort"] == "medium" and transport.payload["stream"]
    assert "thinking" not in transport.payload


def test_company_advice_deadline_is_total_no_second_request_or_late_db_write():
    import threading
    import time
    from feishu_rag.llm import AdviceTimeout

    arrived, finished = threading.Event(), threading.Event()
    requests, usage = [], []

    def slow(url, headers, payload, timeout):
        requests.append((payload["reasoning_effort"], timeout))
        arrived.wait(2)
        finished.set()
        return 200, b'{"model":"MiniMax-M4","choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}'

    client = DeepSeekClient("dummy", "https://api.minimax.cn/v1", "MiniMax-M4",
                            transport=slow, usage_sink=lambda *args: usage.append(args))
    start = time.monotonic()
    try:
        with pytest.raises(AdviceTimeout):
            client.complete_json("sys", "data", purpose="quality_slides", advice_timeout=0.15)
        assert time.monotonic() - start < 1 and not finished.is_set()
    finally:
        arrived.set()
    assert finished.wait(1) and requests == [("medium", 0.15)] and not usage


def test_m4_timely_advice_records_usage_on_owner_thread_and_does_not_shorten_review():
    import threading
    calls, usage = [], []

    def reply(url, headers, payload, timeout):
        calls.append(timeout)
        return 200, b'{"model":"MiniMax-M4","usage":{"total_tokens":10},"choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}'

    client = DeepSeekClient("dummy", "https://api.minimax.cn/v1", "MiniMax-M4",
                            transport=reply, usage_sink=lambda *data: usage.append((threading.get_ident(), data)))
    for purpose, opts in (("quality_slides", {"advice_timeout": 30}), ("document_report", {}), ("quality_slides", {})):
        assert client.complete_json("sys", "data", purpose=purpose, **opts) == {}
    assert calls == [30, 180, 180]
    assert len(usage) == 3 and all(owner == threading.get_ident() and data[-1] == 10 for owner, data in usage)


def test_slow_stream_closes_on_deadline_without_consuming_late_text(monkeypatch):
    import threading
    from feishu_rag.llm import AdviceTimeout

    done, unlock = threading.Event(), threading.Event()
    seen = []

    class Stream:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            done.set()

        def __iter__(self):
            yield b'data: {"model":"MiniMax-M4","choices":[]}'
            unlock.wait(2)
            yield b": heartbeat"
            seen.append("read past cancellation")
            yield b"data: [DONE]"

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: Stream())
    client = DeepSeekClient("dummy", "https://api.minimax.cn/v1", "MiniMax-M4")
    try:
        with pytest.raises(AdviceTimeout):
            client.complete_json("sys", "data", purpose="quality_slides", advice_timeout=0.15)
    finally:
        unlock.set()
    assert done.wait(1) and seen == []


@pytest.mark.parametrize("value", [True, -1, 0, float("inf"), float("nan"), "30", 181])
def test_invalid_advice_timeout_makes_no_request(value):
    transport = FakeTransport()
    client = DeepSeekClient("dummy", "https://api.minimax.cn/v1", "MiniMax-M4", transport=transport)
    with pytest.raises(ValueError):
        client.complete_json("sys", "data", purpose="quality_slides", advice_timeout=value)
    assert not transport.payload
