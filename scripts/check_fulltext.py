"""验证预处理正文；可显式测试 IM 上传，但绝不向员工发消息。"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import sqlite3
import time
import tempfile
from pathlib import Path

from feishu_rag.config import Settings
from feishu_rag.feishu_client import FeishuClient
from feishu_rag.rag import RagService
from feishu_rag.store import IndexStore


@contextmanager
def readonly_snapshot(path):
    """生产库只读打开，初始化和迁移仅作用于临时的一致性备份。"""
    if not path.is_file():
        raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory(prefix="rag-fulltext-check-") as temporary:
        copy = Path(temporary) / "snapshot.sqlite3"
        source = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        destination = sqlite3.connect(copy)
        try:
            source.backup(destination)
        finally:
            source.close()
            destination.close()
        store = IndexStore(copy)
        try:
            yield store
        finally:
            store.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--baseline-db", type=Path)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["files"]
    if not entries:
        raise ValueError("清单没有待核验文档")
    with readonly_snapshot(args.db) as store:
        rag = RagService(store, None)
        answers = []
        started = time.perf_counter()
        for entry in entries:
            title = Path(entry["source"]).stem
            answer = rag.answer(f"请完整输出《{title}》")
            body = (args.manifest.parent / entry["markdown"]).read_bytes().decode("utf-8")
            assert answer.status == "answerable", (title, answer.text)
            if answer.markdown is not None:
                assert hashlib.sha256(answer.markdown.encode()).hexdigest() == entry["markdown_sha256"]
            else:
                assert answer.text.endswith(body)
            assert store.fulltext_snapshot_valid(answer.document_source_id, answer.document_checksum,
                                                answer.knowledge_revision, answer.document_scope)
            answers.append(answer)
        print(f"fulltext_verified={len(answers)} model_calls=0 read_seconds={time.perf_counter()-started:.4f}", flush=True)
        if args.baseline_db:
            baseline = sqlite3.connect(args.baseline_db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                old_facts = baseline.execute("SELECT COUNT(*) FROM structured_facts").fetchone()[0]
                current_facts = store.connection.execute("SELECT COUNT(*) FROM structured_facts").fetchone()[0]
                assert current_facts >= old_facts
                print(f"baseline_facts={old_facts} current_facts={current_facts}", flush=True)
            finally:
                baseline.close()
        if args.upload:
            settings = Settings.from_env()
            client = FeishuClient(settings.feishu_app_id, settings.feishu_app_secret)
            calls = []
            transport = client._file_transport
            client._file_transport = lambda *values: (calls.append(1) or transport(*values))
            uploads = 0
            for answer in answers:
                if answer.markdown is not None:
                    key = client.upload_markdown(answer.filename, answer.markdown)
                    assert key == client.upload_markdown(answer.filename, answer.markdown)
                    uploads += 1
            assert len(calls) == uploads
            print(f"im_upload_verified={uploads} upload_calls={len(calls)} employee_messages=0", flush=True)
        print(f"documents={store.count_documents()} chunks={store.count_chunks()} revision={store.knowledge_revision()}")
        assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        print("integrity=ok")


if __name__ == "__main__":
    main()
