"""Build a blank company master from the approved reference offline, never from chat uploads."""
import hashlib
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation


def prepare(source, target):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "738883f9d85c01d7a96035c586d8b76d462bd5519ad54f378e8051af5e39632e":
        raise ValueError("范本变化，请重新核对页码、表格与保留的图形")
    deck = Presentation(BytesIO(raw))
    keep = {1: range(10), 2: range(31), 3: range(6), 4: range(5), 5: range(6),
            9: range(30), 10: (0, 1, 2, 3, 5), 13: range(5), 15: range(5),
            16: (0, 1, 2, 3, 7), 17: (0, 1, 2, 4), 18: (0, 1, 2, 4), 19: range(9)}
    for page, slide in enumerate(deck.slides, 1):
        for i, shape in enumerate(list(slide.shapes)):
            el = shape._element
            if i not in keep.get(page, range(4)):
                el.getparent().remove(el)
                continue
            if page == 1 and i == 7:
                shape.text = "8D 分析改善报告"
            if page == 9 and i == 4:
                shape.text = ""
            if page == 9 and i == 16:
                shape.text = "待验证"
            if page in (11, 14) and i == 1:
                shape.text = "D4.原因分析  |  规格与验证条件" if page == 11 else "关联项目风险排查"
            if shape.has_table:
                for y, row in enumerate(shape.table.rows):
                    for x, cell in enumerate(row.cells):
                        label = (page == 1 and x == 0) or (page != 1 and y == 0 and page != 10)
                        if not label:
                            cell.text = ""
        for item in slide._element.xpath(".//p:custDataLst | .//p:timing | .//a:hlinkClick"):
            item.getparent().remove(item)
        for node in slide._element.xpath(".//p:cNvPr"):
            node.attrib.pop("descr", None)
            node.attrib.pop("title", None)
            node.set("name", "元素 " + node.get("id"))
        used = {v for node in slide._element.iter() for v in node.attrib.values() if v.startswith("rId")}
        for rel in list(slide.part.rels.values()):
            if rel.reltype.endswith("/slideLayout") or (rel.rId in used and rel.reltype.endswith(("/image", "/hdphoto"))):
                continue
            slide.part.drop_rel(rel.rId)
    for item in deck._element.xpath(".//p:custDataLst"):
        item.getparent().remove(item)
    for rel in list(deck.part.rels.values()):
        if rel.reltype.endswith(("/commentAuthors", "/tags")):
            deck.part.drop_rel(rel.rId)
    package = deck.part.package
    for rel in list(package._rels.values()):
        if rel.reltype.endswith(("/thumbnail", "/custom-properties")):
            package._rels.pop(rel.rId)
    for rel in list(package.iter_rels()):
        if rel.is_external:
            raise ValueError("范本不得含外链")
    for kind in ("author", "last_modified_by", "title", "subject", "keywords", "comments"):
        setattr(deck.core_properties, kind, "")
    buf = BytesIO()
    deck.save(buf)
    with ZipFile(buf) as z, ZipFile(target, "w") as output:
        for info in z.infolist():
            data = z.read(info)
            if info.filename == "docProps/app.xml":
                data = b'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"/>'
            if info.filename.startswith(("ppt/notesSlides/", "ppt/embeddings/")):
                raise ValueError(info.filename)
            output.writestr(info, data)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
