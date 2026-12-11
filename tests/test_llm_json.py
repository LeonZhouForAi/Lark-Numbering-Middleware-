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
