"""DeepSeek OpenAI 兼容 Chat Completions 客户端。"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from .retry import RetryPolicy


_SQLITE_INT_MAX = 2**63 - 1


class DeepSeekError(RuntimeError):
    """模型调用失败，错误信息不包含密钥。"""


class AdviceTimeout(DeepSeekError):
    """The editable company draft can be delivered without model suggestions."""


Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, bytes]]


class _DeepSeekNetworkError(RuntimeError):
    pass


def _stream_completion(lines, cancelled=None):
    parts = []
    usage = {}
    finish = None
    model = None
    for line in lines:
        if cancelled is not None and cancelled.is_set():
            raise AdviceTimeout()
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        event = json.loads(raw)
        model = event.get("model") or model
        usage = event.get("usage") or usage
        for choice in event.get("choices") or ():
            content = choice.get("delta", {}).get("content")
            if content:
                parts.append(content)
            finish = choice.get("finish_reason") or finish
    return json.dumps({"model": model, "usage": usage, "choices": [
        {"message": {"content": "".join(parts)}, "finish_reason": finish}
    ]}).encode()


def _urllib_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float,
                      *, cancelled=None) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if cancelled is not None and cancelled.is_set():
                raise AdviceTimeout()
            return response.status, _stream_completion(response, cancelled) if payload.get("stream") else response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _DeepSeekNetworkError from exc


# Never let late network reads accumulate without a bound, even with a stuck provider.
_ADVICE_SLOTS = threading.BoundedSemaphore(32)


def _bounded_advice(transport, url, headers, payload, seconds):
    """Only the HTTP exchange leaves the worker. Usage, SQLite and replies stay on the caller."""
    result = Future()
    cancelled = threading.Event()

    def exchange():
        try:
            if cancelled.is_set():
                return
            options = {"cancelled": cancelled} if transport is _urllib_transport else {}
            result.set_result(transport(url, headers, payload, seconds, **options))
        except Exception as exc:
            result.set_exception(exc)
        finally:
            _ADVICE_SLOTS.release()

    worker = threading.Thread(target=exchange, daemon=True, name="company-8d-advice")
    if not _ADVICE_SLOTS.acquire(blocking=False):
        raise DeepSeekError("建议生成繁忙")
    try:
        worker.start()
    except Exception:
        _ADVICE_SLOTS.release()
        raise
    try:
        return result.result(timeout=seconds)
    except TimeoutError as exc:
        cancelled.set()
        raise AdviceTimeout() from exc


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-v4-flash",
        transport: Transport | None = None,
        timeout: float = 30.0,
        retry_policy: RetryPolicy | None = None,
        usage_sink: Any | None = None,
    ):
        if not api_key.strip():
            raise DeepSeekError("缺少 DeepSeek API Key")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._transport = transport or _urllib_transport
        self.retry_policy = retry_policy or RetryPolicy()
        self._usage_sink = usage_sink

    def __repr__(self) -> str:
        return f"DeepSeekClient(base_url={self.base_url!r}, model={self.model!r})"

    @staticmethod
    def _token_count(value: Any) -> int:
        return (
            value
            if type(value) is int and 0 <= value <= _SQLITE_INT_MAX
            else 0
        )

    def _record_usage(self, data: dict[str, Any], purpose: str) -> None:
        if self._usage_sink is None:
            return
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = self._token_count(usage.get("prompt_tokens"))
        completion_tokens = self._token_count(usage.get("completion_tokens"))
        total_value = usage.get("total_tokens")
        total_tokens = (
            self._token_count(total_value)
            if total_value is not None
            else min(prompt_tokens + completion_tokens, _SQLITE_INT_MAX)
        )
        recorder = getattr(self._usage_sink, "record_llm_usage", self._usage_sink)
        recorder(
            self.model,
            purpose,
            prompt_tokens,
            completion_tokens,
            total_tokens,
        )

    def _chat_completion(self, payload: dict[str, Any], purpose: str, *, advice_timeout=None) -> str:
        minimax = self.model == "MiniMax-M4" and self.base_url == "https://api.minimax.cn/v1"
        if minimax:
            payload.pop("temperature", None)
            payload.pop("thinking", None)
            if payload.pop("response_format", None):
                payload["messages"][0]["content"] += "\n仅返回一个合法 JSON 对象，不使用 Markdown 代码块。"
            payload.update(stream=True, reasoning_effort="medium", max_tokens=24576,
                           stream_options={"include_usage": True})

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        provider = "MiniMax" if minimax else "DeepSeek"
        try:
            if minimax and advice_timeout is not None:
                status, raw = _bounded_advice(self._transport, url, headers, payload, advice_timeout)
            else:
                status, raw = self._transport(url, headers, payload, max(self.timeout, 180) if minimax else self.timeout)
        except AdviceTimeout:
            raise
        except Exception as exc:
            raise DeepSeekError(
                f"{provider} 请求结果不明，已停止自动重试；费用请以服务商账单为准"
            ) from exc
        if status == 401:
            raise DeepSeekError(f"{provider} API Key 无效或已过期")
        if status == 429:
            raise DeepSeekError(f"{provider} API 额度或频率受限，请稍后重试")
        if status >= 500:
            raise DeepSeekError(f"{provider} 服务暂时不可用，请稍后重试")
        if status >= 400:
            raise DeepSeekError(f"{provider} API 请求失败（HTTP {status}）")
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise TypeError
            if minimax and data.get("model") != self.model:
                raise DeepSeekError("服务商返回的模型与配置不符")
            self._record_usage(data, purpose)
            choice = data["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError("模型选择项无效")
            if (minimax or purpose in {"document_report", "eight_d_generation", "quality_slides"}) and choice.get("finish_reason") != "stop":
                raise DeepSeekError("报告正文章节未确认完整结束")
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DeepSeekError(f"{provider} 返回了无法解析的结果") from exc
        if not isinstance(content, str) or not content.strip():
            raise DeepSeekError(f"{provider} 返回了空答案")
        return content.strip()

    def complete(
        self, system_prompt: str, user_prompt: str, *, purpose: str = "answer"
    ) -> str:
        return self._chat_completion(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "temperature": 0.1,
                "max_tokens": 1200,
            },
            purpose,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        purpose: str = "chunking",
        max_tokens: int = 2000,
        advice_timeout: float | None = None,
    ) -> dict[str, Any]:
        if advice_timeout is not None and (
            purpose != "quality_slides" or isinstance(advice_timeout, bool)
            or not isinstance(advice_timeout, (int, float)) or not 0 < advice_timeout <= 180
        ):
            raise ValueError("advice_timeout 仅适用于报告建议，须在 0 到 180 秒之间")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 8000:
            raise ValueError("max_tokens 超出允许范围")
        content = self._chat_completion(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "temperature": 0,
                "max_tokens": max_tokens,
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
            },
            purpose, advice_timeout=advice_timeout,
        )
        try:
            result = json.loads(content)
        except (TypeError, ValueError) as exc:
            raise DeepSeekError("DeepSeek 返回了无法解析的 JSON") from exc
        if not isinstance(result, dict):
            raise DeepSeekError("DeepSeek JSON 输出必须是对象")
        return result


def qa_client(settings, store, retry_policy):
    """Only ordinary knowledge requests opt into a second provider. No cross-provider retry."""
    if not settings.qa_api_key:
        return None
    return DeepSeekClient(settings.qa_api_key, settings.qa_base_url, settings.qa_model,
                          retry_policy=retry_policy, usage_sink=store)
