"""Deterministic document-level requests; never synthesize full text from chunks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


CONVERTER_VERSION = "markdown-v1"
DIRECT_TEXT_MAX_BYTES = 3500
ATTACHMENT_MAX_BYTES = 30 * 1024 * 1024
_IDENTIFIER_RE = re.compile(r"(?<![a-z0-9])[a-z0-9]*\d[a-z0-9]*(?:[-_][a-z0-9]+)*(?![a-z0-9])", re.I)
_EXTENSION_RE = re.compile(r"\.(?:docx?|xlsx?|pptx?|pdf|txt|md|csv|wps)$", re.I)


@dataclass(frozen=True)
class FulltextRequest:
    target: str
    chapter: str | None = None


def parse_fulltext_request(question: str) -> FulltextRequest | None:
    explicit = bool(re.search(r"全文|(?:完整|详细)(?:输出|发给我|发送)|完整(?:展开|内容|正文|文档|资料)|完整(?:发|给)|(?:报告|文档|资料).*(?:完整|全部)(?:发|给|内容)", question))
    detail = bool(re.search(r"详细(?:介绍|讲解|说明)", question))
    if detail and not explicit:
        # A general request for more detail is a business question, not a file request.
        explicit = bool(
            (
                any(re.search(r"[a-z]", value, re.I) for value in _IDENTIFIER_RE.findall(question))
                and re.search(r"报告|文档|资料|文件", question)
            )
            or re.search(r"《[^》]+》|(?:这份|该|这个)文档", question)
        )
    if not explicit:
        return None
    quoted_document = re.search(r"《([^》]+)》", question)
    chapter = None
    chapter_match = re.search(r'[“「『"]([^”」』"]+)[”」』"]', question)
    chapter_requested = bool(re.search(r"章节|第[一二三四五六七八九十\d]+[章节]|的.+(?:部分|小节)", question))
    if chapter_requested or (quoted_document and chapter_match):
        if chapter_match:
            chapter = chapter_match[1].strip()
        else:
            named_chapter = re.search(r"(?:中的|的)(.+?)(?:章节|小节|部分)", question)
            chapter = named_chapter[1].strip() if named_chapter else ""
    if quoted_document:
        return FulltextRequest(quoted_document[1].strip(), chapter)
    target = re.sub(r"^(?:请|麻烦|帮我|请帮我|把|将|给我)+", "", question.strip())
    target = re.sub(r"详细(?:介绍|讲解|说明|输出|发给我|发送)|全文|完整(?:输出|内容|正文|文档|资料)|完整|全部", "", target)
    target = re.sub(r"(?:发给我|给我|发我|输出|发送|展开|看看|一下|的内容|内容|正文)", "", target)
    target = re.sub(r"的.+(?:章节|小节|部分)$", "", target)
    target = target.strip(" ，,。.!！?？《》\"'：:")
    return FulltextRequest(target, chapter)


def _compact(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _EXTENSION_RE.sub("", text)
    return "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]+", text))


def exact_title_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"\s+", "", _EXTENSION_RE.sub("", value))


def matching_documents(query: str, rows: list) -> list:
    target = _compact(query)
    if not target:
        return []
    exact = [row for row in rows if target in {_compact(row["title"]), _compact(row["document_code"])}]
    if exact:
        return exact
    identifiers = {value.casefold() for value in _IDENTIFIER_RE.findall(query) if len(value) >= 4}
    if identifiers:
        topic = "".join(re.findall(r"[\u4e00-\u9fff]+", query))
        topic = re.sub(r"不良|分析|报告|文档|资料|文件", "", topic)
        return [
            row for row in rows
            if identifiers <= {
                value.casefold() for value in _IDENTIFIER_RE.findall(row["title"] + " " + row["document_code"])
            }
            and (not topic or topic in re.sub(r"不良|分析|报告|文档|资料|文件", "", _compact(row["title"])))
        ]
    if len(target) < 4:
        return []
    return [row for row in rows if target in _compact(row["title"])]


def markdown_filename(title: str) -> str:
    stem = _EXTENSION_RE.sub("", title)
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")[:120]
    if not stem or stem.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        stem = "文档_" + stem
    return stem + ".md"


def _markdown_headings(markdown: str) -> list[tuple[int, str, int]]:
    headings: list[tuple[int, str, int]] = []
    in_fence = False
    has_slides = False
    offset = 0
    lines = markdown.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if re.match(r"^\s*(?:```|~~~)", line):
            in_fence = not in_fence
        slide = re.fullmatch(r"<!-- Slide number: ([1-9]\d*) -->\s*", line)
        if slide and not in_fence:
            headings.append((2, f"第{slide[1]}页", offset))
            has_slides = True
        match = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match and not in_fence:
            headings.append((len(match[1]), match[2], offset))
        elif not in_fence and line.strip() and index + 1 < len(lines):
            underline = re.fullmatch(r" {0,3}(=+|-+)\s*", lines[index + 1])
            if underline and not re.fullmatch(r"\s*[-=]+\s*", line):
                headings.append((1 if underline[1][0] == "=" else 2, line.strip(), offset))
        offset += len(line)
    if has_slides:
        headings = [entry for entry in headings if entry[1].strip().casefold() != "notes:"]
    return headings


def markdown_section(markdown: str, heading: str) -> str | None:
    """Return one exact heading and descendants without changing source bytes."""
    def normalized(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).casefold().strip(" *`_").split())

    headings = _markdown_headings(markdown)
    matches = [index for index, (_, title, _) in enumerate(headings) if normalized(title) == normalized(heading)]
    if len(matches) != 1:
        return None
    index = matches[0]
    level, _, start = headings[index]
    end = next((offset for next_level, _, offset in headings[index + 1:] if next_level <= level), len(markdown))
    return markdown[start:end]


def markdown_toc(markdown: str) -> str:
    headings = ["- " + title[:100] for _, title, _ in _markdown_headings(markdown)[:20]]
    return "\n".join(headings) if headings else "（文档无可提取的标题目录）"
