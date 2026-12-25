"""飞书开放平台客户端：机器人回复与知识库只读同步接口。"""

from __future__ import annotations

import json
import hashlib
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from typing import Any

from .retry import RetryPolicy, run_with_retry


class FeishuAPIError(RuntimeError):
    """飞书 API 调用失败。"""


class FeishuReplyNotSentError(FeishuAPIError):
    """回复请求尚未发送，可以安全重试。"""


Transport = Callable[[str, str, dict[str, str], dict[str, Any] | None, float], tuple[int, bytes]]
FileTransport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]
ResourceTransport = Callable[[str, dict[str, str], float, int], tuple[int, bytes]]


class _ResourceRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise FeishuAPIError("附件下载跳转必须使用 HTTPS")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urllib.parse.urlparse(newurl).hostname != urllib.parse.urlparse(req.full_url).hostname:
            redirected.remove_header("Authorization")
        return redirected


def _resource_transport(url: str, headers: dict[str, str], timeout: float, limit: int) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.build_opener(_ResourceRedirect()).open(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            if length and int(length) > limit:
                raise FeishuAPIError("附件超过下载上限")
            body = response.read(limit + 1)
            if len(body) > limit:
                raise FeishuAPIError("附件超过下载上限")
            return response.status, body
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise FeishuAPIError("消息附件下载失败，请稍后重新上传") from exc


def _upload_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FeishuAPIError("附件上传结果未确认") from exc


class _FeishuNetworkError(RuntimeError):
    pass


def _urllib_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _FeishuNetworkError from exc


class FeishuClient:
    base_url = "https://open.feishu.cn"

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        transport: Transport | None = None,
        timeout: float = 20.0,
        retry_policy: RetryPolicy | None = None,
        file_transport: FileTransport | None = None,
        resource_transport: ResourceTransport | None = None,
    ):
        self.app_id = app_id
        self._app_secret = app_secret
        self.timeout = timeout
        self._transport = transport or _urllib_transport
        self.retry_policy = retry_policy or RetryPolicy()
        self._tenant_token = ""
        self._tenant_token_expires_at = 0.0
        self._tenant_token_lock = threading.Lock()
        self._file_transport = file_transport or _upload_transport
        self._markdown_keys: dict[str, str] = {}
        self._markdown_lock = threading.Lock()
        self._resource_transport = resource_transport or _resource_transport

    def __repr__(self) -> str:
        return f"FeishuClient(app_id={self.app_id!r}, base_url={self.base_url!r})"

    def _raw_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        query: dict[str, str] | None = None,
        token: str | None = None,
        retryable: bool | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        status, raw = self._request(
            method,
            url,
            headers,
            payload,
            retryable=method == "GET" if retryable is None else retryable,
        )
        if status >= 400:
            raise FeishuAPIError(f"飞书 API 请求失败（HTTP {status}）")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise FeishuAPIError("飞书 API 返回了无法解析的结果") from exc
        if data.get("code", 0) != 0:
            raise FeishuAPIError(f"飞书 API 返回错误（code {data.get('code')}）")
        return data

    @staticmethod
    def _retryable_exception(exc: Exception) -> bool:
        return isinstance(
            exc,
            (_FeishuNetworkError, urllib.error.URLError, TimeoutError, OSError),
        )

    def _request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        *,
        retryable: bool,
    ) -> tuple[int, bytes]:
        def request() -> tuple[int, bytes]:
            return self._transport(method, url, headers, payload, self.timeout)

        try:
            if retryable:
                return run_with_retry(
                    request,
                    self.retry_policy,
                    retry_result=lambda result: result[0] == 429
                    or 500 <= result[0] < 600,
                    retry_exception=self._retryable_exception,
                )
            return request()
        except Exception as exc:
            if self._retryable_exception(exc):
                raise FeishuAPIError(
                    "无法连接飞书开放平台，请检查服务器网络"
                ) from exc
            raise

    def tenant_access_token(self) -> str:
        if self._tenant_token and time.time() < self._tenant_token_expires_at - 60:
            return self._tenant_token
        with self._tenant_token_lock:
            if self._tenant_token and time.time() < self._tenant_token_expires_at - 60:
                return self._tenant_token
            data = self._raw_request(
                "POST",
                "/open-apis/auth/v3/tenant_access_token/internal",
                {"app_id": self.app_id, "app_secret": self._app_secret},
                retryable=True,
            )
            token = data.get("tenant_access_token")
            if not isinstance(token, str) or not token:
                raise FeishuAPIError("飞书没有返回 tenant_access_token")
            expire = data.get("expire")
            if type(expire) is not int or not 0 < expire <= 7 * 24 * 3600:
                raise FeishuAPIError("飞书返回了无效的 token 有效期")
            self._tenant_token = token
            self._tenant_token_expires_at = time.time() + expire
            return token

    def reply_text(self, message_id: str, text: str) -> None:
        try:
            token = self.tenant_access_token()
        except FeishuAPIError as exc:
            raise FeishuReplyNotSentError(
                "飞书回复尚未发送：无法获取访问令牌"
            ) from exc
        self._raw_request(
            "POST",
            f"/open-apis/im/v1/messages/{message_id}/reply",
            {"content": json.dumps({"text": text}, ensure_ascii=False), "msg_type": "text"},
            token=token,
            retryable=False,
        )

    def upload_markdown(self, filename: str, markdown: str) -> str:
        """上传预处理后的正文，按文件名与内容缓存 IM file_key，不重新解析原件。"""
        if (not filename.endswith(".md") or len(filename) > 180
                or re.search(r'[\x00-\x1f/\\:*?"<>|]', filename)
                or filename.startswith(".")):
            raise ValueError("无效 Markdown 文件名")
        body = markdown.encode("utf-8")
        if not markdown.strip() or len(body) > 30 * 1024 * 1024:
            raise ValueError("Markdown 文件为空或超过附件上限")
        fingerprint = hashlib.sha256(filename.encode("utf-8") + b"\0" + body).hexdigest()
        with self._markdown_lock:
            if fingerprint in self._markdown_keys:
                return self._markdown_keys[fingerprint]
            key = self._upload_im_file(filename, body, "document.md", "text/markdown; charset=utf-8")
            if len(self._markdown_keys) >= 64:
                self._markdown_keys.clear()
            self._markdown_keys[fingerprint] = key
            return key

    def upload_docx(self, filename: str, body: bytes) -> str:
        """Upload a generated Word file without sharing a cached key across chats."""
        if (not filename.endswith(".docx") or len(filename) > 180
                or re.search(r'[\x00-\x1f/\\:*?"<>|]', filename) or filename.startswith(".")):
            raise ValueError("无效 Word 文件名")
        if not isinstance(body, bytes) or not body.startswith(b"PK\x03\x04") or len(body) > 30 * 1024 * 1024:
            raise ValueError("Word 文件无效或超过附件上限")
        return self._upload_im_file(filename, body, "document.docx",
                                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document")

    def upload_pptx(self, filename: str, body: bytes) -> str:
        if (not filename.endswith(".pptx") or len(filename) > 180 or filename.startswith(".")
                or re.search(r'[\x00-\x1f/\\:*?"<>|]', filename)):
            raise ValueError("无效 PPT 文件名")
        if not isinstance(body, bytes) or not body.startswith(b"PK\x03\x04") or len(body) > 30 * 1024 * 1024:
            raise ValueError("PPT 文件无效或超过附件上限")
        return self._upload_im_file(filename, body, "report.pptx",
                                    "application/vnd.openxmlformats-officedocument.presentationml.presentation")

    def _upload_im_file(self, filename: str, body: bytes, part_name: str, mime_type: str) -> str:
        token = self.tenant_access_token()
        boundary = "hbw-" + uuid.uuid4().hex
        payload = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file_type"\r\n\r\nstream\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file_name"\r\n\r\n{filename}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{part_name}"\r\n'
            f'Content-Type: {mime_type}\r\n\r\n'
        ).encode("utf-8") + body + f"\r\n--{boundary}--\r\n".encode("ascii")
        return self._upload_media_key(token, boundary, payload, "files", "file_key")

    def upload_lesson_image(self, body: bytes) -> str:
        token = self.tenant_access_token()
        boundary = "hbw-" + uuid.uuid4().hex
        payload = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image_type"\r\n\r\nmessage\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="lesson.png"\r\n'
            'Content-Type: image/png\r\n\r\n'
        ).encode("ascii") + body + f"\r\n--{boundary}--\r\n".encode("ascii")
        return self._upload_media_key(token, boundary, payload, "images", "image_key")

    def reply_illustrated_lesson(self, message_id, text, image_key):
        body = {"zh_cn": {"title": "", "content": [[{"tag": "text", "text": text}],
                                                    [{"tag": "img", "image_key": image_key}]]}}
        self._raw_request("POST", f"/open-apis/im/v1/messages/{message_id}/reply",
                          {"msg_type": "post", "content": json.dumps(body, ensure_ascii=False)},
                          token=self.tenant_access_token(), retryable=False)

    def _upload_media_key(self, token, boundary, payload, resource, key_field):
        try:
            status, raw = self._file_transport(
                self.base_url + "/open-apis/im/v1/" + resource,
                {"Authorization": f"Bearer {token}", "Content-Type": f"multipart/form-data; boundary={boundary}"},
                payload, self.timeout,
            )
            data = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise FeishuAPIError("附件上传失败或响应无效") from exc
        if status >= 400 or not isinstance(data, dict) or data.get("code") != 0:
            raise FeishuAPIError("飞书未确认附件上传成功")
        response_data = data.get("data")
        key = response_data.get(key_field) if isinstance(response_data, dict) else None
        if not isinstance(key, str) or not key:
            raise FeishuAPIError("媒体上传未返回资源标识")
        return key

    def reply_file(self, message_id: str, file_key: str) -> None:
        try:
            token = self.tenant_access_token()
        except FeishuAPIError as exc:
            raise FeishuReplyNotSentError("文件回复尚未发送：无法获取访问令牌") from exc
        self._raw_request(
            "POST", f"/open-apis/im/v1/messages/{message_id}/reply",
            {"content": json.dumps({"file_key": file_key}), "msg_type": "file"},
            token=token, retryable=False,
        )

    def tenant_readable(self, object_token: str, kind: str) -> bool:
        """The shared index must not expose a collaborator-only document."""
        info = self._raw_request(
            "GET", f"/open-apis/drive/v2/permissions/{object_token}/public",
            query={"type": kind}, token=self.tenant_access_token(),
        )
        access = info["data"]["permission_public"].get("link_share_entity")
        return access in {"tenant_readable", "tenant_editable"}

    def list_wiki_nodes(
        self,
        space_id: str,
        page_token: str | None = None,
        page_size: int = 50,
        parent_node_token: str | None = None,
    ) -> dict[str, Any]:
        query = {"page_size": str(page_size)}
        if page_token:
            query["page_token"] = page_token
        if parent_node_token:
            query["parent_node_token"] = parent_node_token
        return self._raw_request(
            "GET", f"/open-apis/wiki/v2/spaces/{space_id}/nodes", query=query, token=self.tenant_access_token()
        )

    def get_wiki_node(self, space_id: str, node_token: str) -> dict[str, Any]:
        return self._raw_request(
            "GET", f"/open-apis/wiki/v2/spaces/{space_id}/nodes/{node_token}", token=self.tenant_access_token()
        )

    def get_document_raw_content(self, document_id: str) -> dict[str, Any]:
        return self._raw_request(
            "GET", f"/open-apis/docx/v1/documents/{document_id}/raw_content", token=self.tenant_access_token()
        )

    def download_file(self, file_token: str) -> bytes:
        url = f"{self.base_url}/open-apis/drive/v1/files/{file_token}/download"
        headers = {"Authorization": f"Bearer {self.tenant_access_token()}"}
        status, raw = self._request("GET", url, headers, None, retryable=True)
        if status >= 400:
            raise FeishuAPIError(f"飞书文件下载失败（HTTP {status}）")
        return raw

    def download_message_resource(self, message_id: str, file_key: str, resource_type: str = "file") -> bytes:
        """Only fetch the resource from its received message, never a supplied URL."""
        if resource_type not in {"image", "file"} or not message_id or not file_key:
            raise ValueError("无效消息资源参数")
        if any(len(value) > 512 or re.search(r"[\x00-\x20]", value) for value in (message_id, file_key)):
            raise ValueError("消息资源标识无效")
        url = (self.base_url + "/open-apis/im/v1/messages/" + urllib.parse.quote(message_id, safe="")
               + "/resources/" + urllib.parse.quote(file_key, safe="") + "?type=" + resource_type)
        limit = 50 * 1024 * 1024
        status, body = self._resource_transport(
            url, {"Authorization": f"Bearer {self.tenant_access_token()}"}, self.timeout, limit)
        if not 200 <= status < 300 or not isinstance(body, bytes) or not body or len(body) > limit:
            raise FeishuAPIError("飞书消息附件不可下载、为空或超过 50 MiB")
        if body.lstrip().startswith(b"{") and len(body) < 65536:
            try:
                data = json.loads(body)
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get("code") not in {None, 0} and "msg" in data:
                raise FeishuAPIError("飞书返回附件接口错误，未将其作为资料分析")
        return body
