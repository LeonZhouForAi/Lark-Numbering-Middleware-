"""从经核对的转换缓存生成部署清单，不包含未选择的 DWG。"""
import argparse
import json
import shutil
from pathlib import Path

from prepare_markdown import digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    entries = []
    for meta_path in sorted(args.cache.glob("*.json")):
        item = json.loads(meta_path.read_text(encoding="utf-8"))
        if item.get("converter") != "markitdown-0.1.6-v2":
            continue
        name = item["original_name"]
        if Path(name).name != name or Path(name).suffix.lower() not in {".doc", ".docx", ".pptx", ".xlsx", ".pdf"}:
            raise ValueError("不允许的原件名")
        if Path(item["markdown"]).name != item["markdown"] or "\\" in item["markdown"] or not item["markdown"].endswith(".md"):
            raise ValueError("Markdown 缓存必须是目录内的文件名")
        original, markdown = args.source / name, args.cache / item["markdown"]
        if not original.is_file() or digest(original) != item["source_sha256"]:
            continue  # 内容变化后旧缓存保留审计，但不能再次进入当前清单。
        if digest(markdown) != item["markdown_sha256"]:
            raise ValueError("转换正文发生变化")
        previous = next((entry for entry in entries if entry["source"] == "quality/" + name), None)
        if previous:
            if previous["markdown_sha256"] != item["markdown_sha256"]:
                raise ValueError("同一原件存在不同转换结果，请先核对转换版本")
            continue
        original_dir, md_dir = args.destination / "documents/quality", args.destination / "markdown"
        original_dir.mkdir(parents=True, exist_ok=True)
        md_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, original_dir / name)
        shutil.copyfile(markdown, md_dir / markdown.name)
        entries.append({**item, "source": "quality/" + name, "markdown": "markdown/" + markdown.name})
    if not entries or len({item["source"] for item in entries}) != len(entries):
        raise ValueError("转换缓存为空或有重复来源")
    (args.destination / "manifest.json").write_text(
        json.dumps({"files": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"files": len(entries), "bytes": sum((args.destination / e["markdown"]).stat().st_size for e in entries)}))


if __name__ == "__main__":
    main()
