import io
import zipfile

import pytest

from feishu_rag.attachment_parse import parse_inline, validate_filename, AttachmentParseError


@pytest.mark.parametrize("name", ["drawing.dwg", "old.doc", "old.xls", "run.exe", "archive.zip", "../file.pdf", "x<at>.pdf"])
def test_rejected_formats_and_names(name):
    with pytest.raises(AttachmentParseError):
        validate_filename(name)


def test_text_and_csv_are_read_as_data():
    assert parse_inline("notes.md", "# 现象\n黑屏2台".encode()).text == "# 现象\n黑屏2台"
    assert "不良数" in parse_inline("data.csv", "项目,不良数\n黑屏,2".encode("gb18030")).text


def test_empty_and_binary_text_are_not_material():
    for data in (b"", b"\x00\x01\x02"):
        with pytest.raises(AttachmentParseError):
            parse_inline("notes.txt", data)


def test_docx_text_and_table():
    from docx import Document
    document = Document()
    document.add_paragraph("现场记录：黑屏2台")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "型号087027D"
    stream = io.BytesIO()
    document.save(stream)
    result = parse_inline("data.docx", stream.getvalue())
    assert "黑屏2台" in result.text and "087027D" in result.text


def test_pptx_text_and_image_warning():
    from pptx import Presentation
    from pptx.util import Inches
    from PIL import Image
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "黑屏原因待验证"
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")
    image.seek(0)
    slide.shapes.add_picture(image, Inches(1), Inches(1))
    stream = io.BytesIO()
    deck.save(stream)
    result = parse_inline("data.pptx", stream.getvalue())
    assert "黑屏原因待验证" in result.text
    assert result.warnings


def test_ooxml_expansion_is_bounded(monkeypatch):
    from feishu_rag import attachment_parse
    monkeypatch.setattr(attachment_parse, "MAX_UNPACKED_BYTES", 20)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "a" * 100)
    with pytest.raises(AttachmentParseError):
        parse_inline("data.docx", stream.getvalue())


def test_image_is_ocr_text_not_visual_diagnosis(monkeypatch):
    import pytesseract
    from PIL import Image
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *args, **kwargs: "现场批次2608")
    stream = io.BytesIO()
    Image.new("RGB", (3, 3)).save(stream, format="PNG")
    result = parse_inline("image.png", stream.getvalue())
    assert "2608" in result.text
    assert any("不" in warning and "判定" in warning for warning in result.warnings)


def test_pdf_page_limit_before_ocr():
    from pypdf import PdfWriter
    document = PdfWriter()
    for _ in range(61):
        document.add_blank_page(width=100, height=100)
    stream = io.BytesIO()
    document.write(stream)
    with pytest.raises(AttachmentParseError):
        parse_inline("data.pdf", stream.getvalue())


def test_spawn_worker_roundtrip_preserves_large_text():
    from feishu_rag.attachment_parse import parse_attachment
    text = "材料记录，不是检验结论。\n" * 2500
    assert parse_attachment("材料.txt", text.encode()).text == text.strip()


def test_native_ppt_chart_data_is_not_silently_reported_complete():
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "品质趋势，数据须人工复核"
    chart = CategoryChartData()
    chart.categories = ["A"]
    chart.add_series("不良率", [0.25])
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1), Inches(4), Inches(3), chart)
    stream = io.BytesIO()
    deck.save(stream)
    result = parse_inline("品质趋势.pptx", stream.getvalue())
    assert result.warnings and any("图表" in item for item in result.warnings)


def test_spawn_timeout_is_bounded_and_cleans_parent_directory(monkeypatch, tmp_path):
    from feishu_rag import attachment_parse
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(AttachmentParseError, match="超时"):
        attachment_parse.parse_attachment("材料.txt", b"data", timeout=0.00001)
    assert not list(tmp_path.glob("rag-task-raw-*"))
