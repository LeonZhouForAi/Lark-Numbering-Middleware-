"""Bounded, data-only extraction for private task materials; never execute attachments."""
from __future__ import annotations

import io
import multiprocessing
import os
import queue
import re
import signal
import tempfile
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_UNPACKED_BYTES = 200 * 1024 * 1024
MAX_TEXT_CHARS = 60000
FORMATS = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".png", ".jpg", ".jpeg", ".webp"}


class AttachmentParseError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedAttachment:
    text: str
    warnings: tuple[str, ...] = ()


def validate_filename(filename: str) -> str:
    if not isinstance(filename, str) or not filename or len(filename) > 180 or re.search(r'[\x00-\x1f/\\<>:"|?*]', filename):
        raise AttachmentParseError("文件名无效，请使用普通文件名重新上传。")
    suffix = Path(filename).suffix.lower()
    if suffix == ".dwg":
        raise AttachmentParseError("DWG 当前不处理，请不要上传图纸进行本任务分析。")
    if suffix in {".doc", ".xls", ".ppt"}:
        raise AttachmentParseError("请先将旧版 Office 文件另存为 DOCX/XLSX/PPTX 或 PDF。")
    if suffix not in FORMATS:
        raise AttachmentParseError("不支持该格式；支持 PDF、DOCX、XLSX、PPTX、TXT/MD/CSV 和图片文字 OCR。")
    return suffix


def _zip_check(data: bytes, expected: str) -> int:
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise AttachmentParseError("文件内容与 Office 扩展名不符，请重新另存。")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.infolist()
        if len(info) > 10000 or sum(item.file_size for item in info) > MAX_UNPACKED_BYTES:
            raise AttachmentParseError("Office 文件展开量过大，请拆分后上传。")
        if any(item.flag_bits & 1 or "vbaproject" in item.filename.casefold() for item in info):
            raise AttachmentParseError("加密或含宏文件不处理，请另存无宏文件。")
        if expected not in archive.namelist():
            raise AttachmentParseError("不是有效的对应 Office 格式。")
        return sum("/media/" in item.filename and not item.is_dir() for item in info)


def parse_inline(filename: str, data: bytes, working_directory: str | None = None) -> ParsedAttachment:
    """Only used inside the bounded worker in production; exposed for format tests."""
    suffix = validate_filename(filename)
    if not data or len(data) > MAX_FILE_BYTES:
        raise AttachmentParseError("附件为空或超过单文件 50 MiB 上限。")
    warnings = []
    if suffix in {".txt", ".md", ".csv"}:
        if b"\0" in data:
            raise AttachmentParseError("不是可读取的文本文件。")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = data.decode("gb18030")
            except UnicodeDecodeError as exc:
                raise AttachmentParseError("文本编码不支持，请另存 UTF-8。") from exc
        if any(ord(c) < 32 and c not in "\t\n\r" for c in text):
            raise AttachmentParseError("文本包含二进制控制字符。")
    elif suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        from PIL import Image
        import pytesseract
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > 25_000_000:
                raise AttachmentParseError("图片格式或像素量超出限制。")
            text = pytesseract.image_to_string(image, lang="chi_sim+eng", timeout=30)
        warnings.append("图片仅提取 OCR 文字，不代表已对照片中的缺陷、尺寸或状态作视觉判定。")
    elif suffix == ".pptx":
        _zip_check(data, "ppt/presentation.xml")
        from pptx import Presentation
        deck = Presentation(io.BytesIO(data))
        if len(deck.slides) > 200:
            raise AttachmentParseError("PPT 超过 200 页，请拆分。")
        parts = []
        def shapes_text(shapes, depth=0):
            if depth > 8:
                raise AttachmentParseError("PPT 分组嵌套过深。")
            for shape in shapes:
                if hasattr(shape, "shapes"):
                    yield from shapes_text(shape.shapes, depth + 1)
                if shape.has_text_frame:
                    yield shape.text_frame.text
                if shape.has_table:
                    for row in shape.table.rows:
                        yield " | ".join(cell.text for cell in row.cells)
        for index, slide in enumerate(deck.slides, 1):
            parts.append(f"## 第{index}页\n" + "\n".join(shapes_text(slide.shapes)))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                parts.append(slide.notes_slide.notes_text_frame.text)
        text = "\n\n".join(parts)
        warnings.append("PPT 中的图片、图表和箭头不保证完整识别，请提供关键现象与图表数据的文字说明。")
    else:
        if suffix in {".docx", ".xlsx"}:
            expected = "word/document.xml" if suffix == ".docx" else "xl/workbook.xml"
            if _zip_check(data, expected):
                warnings.append("Office 中的图片与嵌入对象未完整识别，不能当作已确认检验结论。")
        if suffix == ".pdf":
            from pypdf import PdfReader
            if not data.lstrip().startswith(b"%PDF-"):
                raise AttachmentParseError("附件内容不是 PDF。")
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise AttachmentParseError("请上传未加密 PDF，不接收解密密码。")
            if len(reader.pages) > 60:
                raise AttachmentParseError("PDF 超过 60 页，请拆分。")
            warnings.append("PDF 图示和复杂版式不保证完整识别；OCR 文字不等同视觉检验。")
        from .ingest import extract_sections
        context = (tempfile.TemporaryDirectory(prefix="rag-material-") if working_directory is None
                   else nullcontext(working_directory))
        with context as directory:
            path = Path(directory) / ("resource" + suffix)
            path.write_bytes(data)
            text = "\n\n".join(section.text for section in extract_sections(path))
    if not text.strip():
        raise AttachmentParseError("未提取到可分析文字，请补充文字说明或上传可复制文字的文档。")
    if len(text) > MAX_TEXT_CHARS:
        raise AttachmentParseError("提取文字超过 60000 字符，请拆分或仅上传本次需要的部分；未截断分析。")
    return ParsedAttachment(text.strip(), tuple(warnings))


def _worker(filename, data, output, directory):
    tempfile.tempdir = directory
    if os.name == "posix":
        os.setsid()
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        except (ValueError, OSError):
            pass
    try:
        result = parse_inline(filename, data, directory)
        output.put((True, result.text, result.warnings))
    except AttachmentParseError as exc:
        output.put((False, str(exc), ()))
    except Exception:
        output.put((False, "附件解析失败，请另存为无加密的新格式或提供文字。", ()))


def parse_attachment(filename: str, data: bytes, timeout: float = 45) -> ParsedAttachment:
    validate_filename(filename)
    if not data or len(data) > MAX_FILE_BYTES:
        raise AttachmentParseError("附件为空或超过单文件 50 MiB 上限。")
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    with tempfile.TemporaryDirectory(prefix="rag-task-raw-") as directory:
        process = context.Process(target=_worker, args=(filename, data, output, directory), daemon=True)
        process.start()
        try:
            try:
                success, text, warnings = output.get(timeout=timeout)
            except queue.Empty as exc:
                raise AttachmentParseError("附件解析超时，请拆分文件或改用可复制文字的 PDF。") from exc
            if not success:
                raise AttachmentParseError(text)
            return ParsedAttachment(text, tuple(warnings))
        finally:
            if process.is_alive():
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        process.terminate()
                else:
                    process.terminate()
            process.join(timeout=5)
            output.close()
