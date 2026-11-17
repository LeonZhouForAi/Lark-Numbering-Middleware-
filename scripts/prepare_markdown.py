"""离线生成 Markdown 缓存及哈希清单；原件与产物不进入 Git。"""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, converted, output):
    from markitdown import MarkItDown

    raw_hash = digest(source)
    conversion_hash = digest(converted)
    key = hashlib.sha256((raw_hash + conversion_hash + "markitdown-0.1.6-v2").encode()).hexdigest()
    md_path = output / (key + ".md")
    meta_path = output / (key + ".json")
    if meta_path.exists() and md_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if digest(md_path) == cached["markdown_sha256"]:
            return cached, False
    warnings = []
    if converted.suffix.lower() in {".pptx", ".docx", ".xlsx"}:
        with zipfile.ZipFile(converted) as archive:
            media = [n for n in archive.namelist() if "/media/" in n and not n.endswith("/")]
            if media:
                warnings.append(f"原件包含 {len(media)} 个图像资源；正文仅含可提取文字/表格，图像、箭头和图示语义未全部识别，请同时查看原件。")
    result = MarkItDown().convert(str(converted))
    text = result.text_content
    if not text.strip():
        raise ValueError("转换结果无正文")
    text = re.sub(r"!\[([^\]]*)\]\(data:[^)]*\)", r"[图像：\1，请查看原件]", text)
    note = "\n\n".join("> 转换说明：" + warning for warning in warnings)
    markdown = f"# {source.stem}\n\n" + (note + "\n\n" if note else "") + text.rstrip() + "\n"
    output.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    meta = {"original_name": source.name, "source_sha256": raw_hash,
            "converted_sha256": conversion_hash, "converter": "markitdown-0.1.6-v2",
            "markdown": md_path.name, "markdown_sha256": digest(md_path), "warnings": warnings}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta, True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--converted", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata, changed = prepare(args.source, args.converted or args.source, args.output)
    print(json.dumps({**metadata, "converted": changed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
