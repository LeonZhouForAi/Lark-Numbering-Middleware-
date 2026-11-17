"""核对原件和预转换正文哈希后接入，不信任清单中的路径。"""
import argparse
import hashlib
import json
from pathlib import Path

from feishu_rag.ingest import index_preconverted_document
from feishu_rag.store import IndexStore


def checked_path(root, relative):
    if Path(relative).is_absolute():
        raise ValueError("只接受相对路径")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("文件超出指定目录")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
    root, cache = args.root.resolve(), args.manifest.resolve().parent
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["files"]
    prepared = []
    for item in entries:
        source = checked_path(root, item["source"])
        md = checked_path(cache, item["markdown"])
        for path, expected in ((source, item["source_sha256"]), (md, item["markdown_sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("文件哈希不一致，停止入库")
        with md.open(encoding="utf-8", newline="") as stream:
            text = stream.read()
        prepared.append((source, text, tuple(item.get("warnings", ()))))
    store = IndexStore(args.db)
    try:
        changed = sum(index_preconverted_document(p, root, store, text, warnings)
                      for p, text, warnings in prepared)
        print(f"files={len(entries)} updated={changed} documents={store.count_documents()} "
              f"chunks={store.count_chunks()} revision={store.knowledge_revision()}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
