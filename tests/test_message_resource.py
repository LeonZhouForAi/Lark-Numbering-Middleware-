import time

import pytest

from feishu_rag.feishu_client import FeishuClient, FeishuAPIError


def test_download_is_bound_to_original_message_and_key():
    calls = []
    def download(url, headers, timeout, limit):
        calls.append((url, headers, limit))
        return 200, b"attachment"
    client = FeishuClient("app", "secret", resource_transport=download)
    client._tenant_token, client._tenant_token_expires_at = "cached", time.time() + 300
    assert client.download_message_resource("om_message", "file_matching", "file") == b"attachment"
    assert calls[0][0] == "https://open.feishu.cn/open-apis/im/v1/messages/om_message/resources/file_matching?type=file"
    assert calls[0][2] == 50 * 1024 * 1024


@pytest.mark.parametrize("status,body", [(403, b"{}"), (200, b""), (200, b'{"code":123,"msg":"denied"}')])
def test_download_rejects_invalid_resource(status, body):
    client = FeishuClient("app", "secret", resource_transport=lambda *args: (status, body))
    client._tenant_token, client._tenant_token_expires_at = "cached", time.time() + 300
    with pytest.raises(FeishuAPIError):
        client.download_message_resource("om_message", "file_key", "file")


def test_invalid_resource_type_never_calls_network():
    client = FeishuClient("app", "secret")
    with pytest.raises(ValueError):
        client.download_message_resource("om_message", "file_key", "url")
