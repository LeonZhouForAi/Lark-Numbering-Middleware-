"""Verify private task generation on a temporary backup, never on source data.

Use --real-model explicitly to authorize one billable synthetic draft request.
No Feishu business messages are sent; private material is not backed up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from feishu_rag.attachment_parse import parse_attachment
from feishu_rag.attachment_tasks import AttachmentAnalysis, AttachmentWorkspace
from feishu_rag.config import Settings
from feishu_rag.llm import DeepSeekClient
from feishu_rag.rag import RagService
from feishu_rag.store import IndexStore


def counts(store):
    return {table: store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("documents", "chunks", "structured_facts", "document_markdown")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--real-model", action="store_true")
    args = parser.parse_args()
    source = args.db.resolve(strict=True)
    if not args.real_model:
        parser.error("必须明确提供 --real-model；本检查会调用一次模型，费用以服务商为准")
    settings = Settings.from_env()
    with tempfile.TemporaryDirectory(prefix="rag-attachment-verification-") as directory:
        target = Path(directory) / "stage.sqlite3"
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original, closing(sqlite3.connect(target)) as backup:
            original.backup(backup)
        store = IndexStore(target)
        try:
            before, revision = counts(store), store.knowledge_revision()
            workspace = AttachmentWorkspace(store)
            raw = ("合成验证资料，不是真实业务记录：型号TEST-ONLY；绑定后出现白点描述，"
                   "缺少样本量、检测条件和复测结果，当前根因待验证。").encode()
            parsed = parse_attachment("合成验证.txt", raw)
            reservation = workspace.begin_upload("synthetic-owner", "synthetic-chat")
            workspace.add_file("synthetic-owner", "synthetic-chat", "synthetic-file", "合成验证.txt",
                               hashlib.sha256(raw).hexdigest(), parsed.text, parsed.warnings, len(raw),
                               expected_task_id=reservation["id"])
            llm = DeepSeekClient(settings.deepseek_api_key, settings.deepseek_base_url, settings.deepseek_model,
                                 usage_sink=store)
            answer = AttachmentAnalysis(workspace, RagService(store, llm)).answer(
                "synthetic-owner", "synthetic-chat",
                "请仅根据合成记录整理简短的待验证分析草稿，区分记录、经验、推测、建议和缺失信息。",
                "synthetic-generate",
            )
            assert answer.status == "answerable", "模型未返回可用草稿"
            content = answer.markdown or answer.text
            assert "待人工核对" in content and "缺失信息" in content
            assert workspace.active("other-owner", "synthetic-chat") is None
            assert workspace.active("synthetic-owner", "other-chat") is None
            assert counts(store) == before and store.knowledge_revision() == revision
            assert workspace.clear("synthetic-owner", "synthetic-chat")
            assert not workspace.task_snapshot_valid("synthetic-owner", "synthetic-chat", answer.task_id, answer.task_revision)
            report = {"synthetic_task_only": True, "real_model_draft": "passed", "source_opened_read_only": True,
                      "permanent_counts_unchanged": before, "knowledge_revision": revision,
                      "actor_chat_isolation": "passed", "clear_fence": "passed",
                      "generated_chars": len(content), "feishu_inbound": "not_tested", "employee_acceptance": "pending"}
            print(json.dumps(report, ensure_ascii=False))
        finally:
            store.close()


if __name__ == "__main__":
    main()
