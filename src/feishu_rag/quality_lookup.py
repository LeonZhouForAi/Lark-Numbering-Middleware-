"""Bounded navigation for controlled quality documents and short follow-ups."""
from __future__ import annotations

import re
import unicodedata

from .document_metadata import bom_model
from .report_draft import references_attachment
from .store import quality_part_numbers


_SIP_DETAILS = {
    "电测": "电测", "缺陷判定": "缺陷判定", "点缺陷": "点缺陷",
    "外观": "外观", "IR孔": "IR孔", "透过率": "透过率",
    "不能都给": "全部判定项目", "都给": "全部判定项目", "全部": "全部判定项目",
}
_DRAWING_DETAILS = {"二维码位置", "贴附精度", "绑定精度", "精度尺寸", "精度尺寸是什么", "位置"}
_INSTRUCTION_SECTIONS = ("作业步骤", "注意事项", "点检记录", "异常反馈")


_INCOMING_FIELDS = (
    "厚度差", "厚度", "尺寸", "外观", "包装", "抽样", "允收", "性能", "可靠性", "检验环境", "检查环境",
    "检验条件", "检验工具", "判定标准", "变形", "翘曲", "刮伤", "划伤", "黑白点", "异物", "色差", "脏污",
    "标签", "环保", "不合格品", "检验项目", "AQL", "检验方法", "检验标准", "来料检验", "原文", "全文",
)
_MATERIAL_ALIASES = {"偏光片": "POL", "灯条": "灯条组件", "LGP": "导光板"}


def incoming_materials(title):
    """Derive material names from current inspection titles, including combined specifications."""
    stem = re.sub(r"\s+", "", unicodedata.normalize("NFKC", title)).upper().split("来料检验")[0]
    stem = re.sub(r"^HBW(?:-[A-Z0-9]+)+?-\d{3}", "", stem)
    if stem in {"铝&铁框", "铝铁框", "铝框&铁框"}:
        return {"铝框", "铁框", "铝铁框", "铝&铁框"}
    return {v for v in re.split(r"[&、/]", stem) if v}


def sampling_context(source, field):
    """Keep general AQLs visible. Withhold only conflicting item values from the generated summary."""
    general = {}
    for page, body in source.items():
        for grade, value in re.findall(r"缺陷\s*[（(](MA|MI)[）)]\s*[:：]\s*AQL\s*=\s*(\d+(?:\.\d+)?)", body):
            general[grade] = (page, value)
    warnings = []
    model_source = source.copy()
    for page, body in source.items():
        rows = re.finditer(r"(?m)^\d+[ \t]*([\u3400-\u9fff]{1,12})\s+(MA|MI)\s+AQL\s*/\s*(\d+(?:\.\d+)?)", body)
        for row in rows:
            item, grade, value = row.groups()
            if grade not in general or field not in ("", item, "抽样", "AQL", "允收", "检验标准", "检验项目"):
                continue
            ref, base = general[grade]
            if float(value) != float(base):
                warnings.append(f"【待确认】{item}抽样：{ref}通用{grade}条款为AQL {base}，"
                                f"{page}{item}行标为{grade}、AQL {value}。适用值请文控核对。")
                model_source[page] = model_source[page].replace(row[0], row[0].split("AQL")[0].rstrip())
    return warnings, model_source


def material_pages(source, material):
    """Keep common clauses and the applicable subsection of combined inspection standards."""
    include = True
    selected = {}
    for page, text in source.items():
        lines = []
        for line in text.splitlines():
            if re.match(r"^\d+\.\d+\s+", line):
                heading = re.match(r"^\d+\.\d+\s+([A-Z]+(?:&[A-Z]+)*)检验标准", line)
                include = not heading or material in heading[1].split("&")
            if include:
                lines.append(line)
        if lines:
            selected[page] = "\n".join(lines)
    return selected


def inspection_limits(source, field):
    """Keep one-line inspection criteria intact when a table row has an explicit threshold."""
    rows = []
    if field not in ("", "外观", "检验项目", "判定标准", "检验标准"):
        return rows
    for page, text in source.items():
        for line in text.splitlines():
            match = re.fullmatch(r"\d+\s+([\u3400-\u9fff]{2,12})\s+(.{1,90}?)\s*[●○].*", line)
            if not match or not re.search(r"[≥≤≦≧＜＞><]", match[2]):
                continue
            item, criterion = match.groups()
            if re.search(r"不可接受允许|不允许允许", criterion):
                criterion = "【待确认】原文判定措辞冲突，请文控核对。"
            rows.append((page, item, criterion))
    return rows


def incoming_lookup(question, previous, titles):
    q = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question)).upper().strip("?。!")
    q = re.sub(r"^(?:麻烦|请问|帮我|请|查一下|查询|那|还有|再说下)+", "", q)
    q = re.sub(r"(?:呢|吗|吧)$", "", q)
    if previous and previous[1] == "incoming" and q in {"继续", "继续分析刚才的问题", "再详细说说", "再详细一点"}:
        return previous
    if q.startswith("HBW-"):
        matches = [t for t in titles if q in {re.sub(r"\s+", "", t.upper()).removesuffix(".MD"), t.split()[0].upper()}]
        if len(matches) == 1:
            materials = incoming_materials(matches[0])
            if len(materials) == 1:
                return next(iter(materials)), "incoming", ""
    names = {name for title in titles for name in incoming_materials(title)}
    aliases = {**{name: name for name in names}, **_MATERIAL_ALIASES}
    for alias in sorted(aliases, key=len, reverse=True):
        if not q.startswith(alias) or aliases[alias] not in names:
            continue
        material = aliases[alias]
        rest = q[len(alias):].lstrip("的")
        if rest in {"", "来料", "检验", "来料检验", "来料检验规范", "来料检验标准", "检验规范", "来料要求",
                    "来料检验要求", "来料标准", "来料怎么检验", "来料检验有哪些项目", "来料检验需要检查哪些项目"}:
            return material, "incoming", ""
        break
    else:
        if not previous or previous[1] != "incoming":
            return None
        rest = q
        material = previous[0]
    field = re.sub(r"^(?:来料检验|来料|检验的|关于|的)", "", rest).lstrip("的")
    field = re.sub(r"(?:的?要求|的?标准|是多少|是什么|有哪些|如何判定|怎么判定|怎么检验|怎么测量|多少)+$", "", field)
    for item in _INCOMING_FIELDS:
        if item in (rest, field):
            return material, "incoming", item
    return None


def quality_lookup(question, previous=()):
    """Return a typed (part, intent, detail) tuple; never store free-form messages."""
    if not question or len(question) > 120 or references_attachment(question):
        return None
    normalized = unicodedata.normalize("NFKC", question).strip(" ?？。！!").upper()
    q = re.sub(r"\s+", "", normalized)
    if re.search(r"审核|审查|评审|生成|撰写|编写|制作|修改|刚上传|这份附件", q):
        return None
    requested = re.sub(r"^(?:请你|请|麻烦|把|给我|发我|发送|我要|搜索一下|搜索|帮我|查找|查询|查一下|打开|调出|提供|下载)+",
                       "", q)
    requested = re.sub(r"(?:发给我|发送给我|给我|发我|发一下|下载一下|下载)$", "", requested)
    requires_original = "下载" in q or bool(re.search(
        r"(?:原件|原文件|原始文件|EXCEL|\.XLSX?|附件)(?:原文|全文)?$", requested))
    bom_title = re.sub(r"(?:原件|原文件|原始文件|(?:原始?)?EXCEL|原文|全文|文件|调出附件|附件|\.MD)$", "", requested)
    if bom := bom_model(bom_title):
        return bom, "bom", "原件" if requires_original else ""
    file_request = re.fullmatch(r"(.{3,90}?)调出附件", q)
    if file_request and "CHECK" in file_request[1] and "SHEET" in file_request[1]:
        return "", "check_sheet", file_request[1]
    if re.fullmatch(r"(?:请问|介绍一下|什么是)?(?:5WHY|五个为什么|五问法)(?:问题)?(?:分析)?"
                    r"(?:法|方法|步骤|流程)?(?:有哪些|是什么|怎么做|怎么用|有哪些步骤|介绍一下)?", q):
        return "", "five_why", ""
    if previous and previous[1] == "five_why" and q in {"原文", "全文", "标准流程", "基本原则"}:
        return "", "five_why", q
    if previous and previous[1] in {"prism", "failure_modes"} and q in {"全文", "原文"}:
        return "", previous[1], q
    if re.fullmatch(r"(?:请问|介绍一下|什么是)?棱镜(?:复盘法?)?(?:有哪些内容|是什么|怎么用|介绍一下|内容)?", q):
        return "", "prism", ""
    if re.fullmatch(r"(?:查询|查找|搜索一下)?(?:功能性不良(?:分析原因)?(?:FAILUREMODE)?|FAILUREMODE|失效模式)"
                    r"(?:资料库|清单|目录|库|有哪些)?", re.sub("[-_]", "", q)):
        return "", "failure_modes", ""
    short = re.fullmatch(r"(?:请|给我|查询|查找|搜索一下|打开)*(SIP|SOP|WI)[-－]?(\d{3})(?:全文|原文)?", q)
    if short:
        return "", "short_code", f"{short[1]}-{short[2]}"
    # Split only known document types at the edge of a six-digit model, not arbitrary product IDs.
    normalized = re.sub(r"(?<![A-Z0-9])((?:HJR)?\d{6}D?)[-_]?(?=(?:SIP|PFMEA|QCP|CP|BOM)(?![A-Z0-9]))",
                        r"\1 ", normalized)
    normalized = re.sub(r"(?<![A-Z0-9])(SIP|PFMEA|QCP|CP|BOM)[-_]?(?=(?:HJR)?\d{6}D?(?![A-Z0-9]))",
                        r"\1 ", normalized)
    parts = quality_part_numbers(normalized)
    if len(parts) > 1:
        return None
    part = next(iter(parts), "")
    old_part, old_kind, old_detail = previous or ("", "", "")
    tail = re.sub(r"(?:LCM-)?(?:HJR)?[0-9]{6}D?(?![A-Z0-9])", "", normalized)
    tail = re.sub(r"\s+", "", tail)
    tail = re.sub(r"^(?:我想知道|请问|请你|请|帮我|那|有关|关于|给我|搜索一下|搜索|查询|查找|查一下)*", "", tail)
    tail = re.sub(r"^(?:型号|机型)?的?", "", tail)
    tail = re.sub(r"(?:罗列给我|列出来|列出|有哪些|有什么|的?资料|呢)+$", "", tail)

    catalog = re.sub(r"^(?:列出|显示|罗列|所有|全部|查看|我要|想看|有哪些|公司|现行|提供)+", "", tail)
    catalog = re.sub(r"(?:文件|清单|目录|列表|一览表|有哪些|罗列给我)+$", "", catalog)
    prior_model = old_part if old_kind in {"model", "model_sip", "general_sip", "control", "bom", "bom_control", "pfmea"} else ""
    if not part and (catalog in {"通用SIP", "SIP通用"} or
                     (old_kind in {"sip", "model_sip", "general_sip", "lb_sip"} and catalog == "通用") or
                     (old_kind == "general_sip" and tail == "SIP")):
        return prior_model, "general_sip", ""
    if not part and catalog == "SIP":
        if prior_model and tail == "SIP":
            return prior_model, "model_sip", ""
        return "", "sip", ""
    pair = re.sub(r"(?:原件|原文件|原始文件|发给我|附件|全文)$", "", tail)
    kinds = re.split(r"[和及与、+&]", pair)
    if len(kinds) == 2 and (part or prior_model) and (
        {"BOM", "物料清单", "多阶材料用量清单"} & set(kinds)
        and {"控制计划", "QCP", "CP"} & set(kinds)
    ):
        return part or prior_model, "bom_control", ""
    if not part and bom_title == "BOM":
        return prior_model, "bom", "原件" if requires_original else ""
    if not part and catalog in {"BOM", "BOM多阶材料用量", "多阶材料用量", "物料", "物料用量"} and (
        catalog == "BOM" or "清单" in tail
    ):
        return prior_model, "bom", ""
    if catalog == "PFMEA":
        return part or prior_model, "pfmea", ""

    if old_kind == "bom" and q in {"原件", "原文", "全文"}:
        return old_part, "bom", "原件" if q == "原件" else old_detail
    if old_part and old_kind in {"model_sip", "general_sip"} and q in {"原文", "全文"}:
        return old_part, old_kind, old_detail
    if old_kind in {"fixture", "screw"} and q in {"原文", "全文"}:
        return old_part, old_kind, "原文"
    if old_kind == "fixture" and q in {*_INSTRUCTION_SECTIONS, "重点管理", "操作步骤"}:
        return old_part, "fixture", q.replace("操作步骤", "作业步骤")
    if re.fullmatch(r"(?:FOB(?:绑定|邦定)?)?阻抗(?:量测|测量)治具(?:的?(?:作业步骤|操作步骤|异常反馈|注意事项|判定标准|怎么操作))?", tail):
        section = next((k for k in _INSTRUCTION_SECTIONS if k in tail.replace("操作步骤", "作业步骤")), "")
        return part or prior_model, "fixture", section
    if not part and re.fullmatch(r"(?:铝&?铁框|铝框|铁框)?(?:来料检验中?,?)?(?:螺丝孔|螺纹孔)"
                                 r"(?:的?(?:检验|判定|如何判定|怎么检验|要求|标准|检验标准|不良))?", tail):
        return "", "screw", ""

    if part and not tail:
        return part, "model", ""
    if tail in {"QCP", "CONTROLPLAN", "控制计划"} or (part and tail == "CP"):
        if not part and old_kind in {"model", "control"}:
            part = old_part
        return part, "control", ""
    if (part or (old_part and old_kind == "model")) and re.fullmatch(
        r"(?:LCM段?)?电测(?:作业指导书|流程|作业步骤)?", tail
    ):
        return part or old_part, "model_sip", "电测作业" if "作业" in tail or "流程" in tail else "电测"
    if ("联宝" in q or re.search(r"(?<![A-Z0-9])LB(?![A-Z0-9])", question, re.I)) and "SIP" in q and not part:
        return "", "lb_sip", ""
    if part and "SIP" in tail:
        if code := re.fullmatch(r"SIP[-_]?(\d+)(?:全文|原文)?", tail):
            return part, "model_sip", "SIP-" + (code[1] if len(code[1]) == 3 else "?")
        detail = next((value for term, value in _SIP_DETAILS.items() if term in tail and term != "电测"), "")
        return part, "model_sip", ("电测" if "电测" in tail else "") + (f"/{detail}" if detail else "")
    if not part and old_kind in {"model_sip", "lb_sip", "general_sip"} and q in _SIP_DETAILS:
        label = _SIP_DETAILS[q]
        pieces = [p for p in old_detail.split("/") if p and p != label] + [label]
        # Keep the last four known topic labels, not the raw conversation.
        return old_part, ("model_sip" if old_kind == "general_sip" and old_part else old_kind), "/".join(pieces[-4:])

    part_for_detail = part or old_part
    if part_for_detail and tail in _DRAWING_DETAILS and (part or old_kind in {"drawing", "precision"}):
        if tail in {"贴附精度", "绑定精度"}:
            return part_for_detail, "precision", tail
        if tail.startswith("精度尺寸") and old_kind == "precision":
            return part_for_detail, "precision", old_detail
        return part_for_detail, "drawing", "二维码位置" if tail == "二维码位置" else ""
    if part and old_kind == "drawing" and part == old_part and tail in {"TLCM", "TLCM工序", "LCM段"}:
        return part, "drawing", old_detail or "TLCM工序"
    if part and (re.fullmatch(r"(?:全套)?图纸(?:文件)?", tail) or tail == "二维码位置"):
        return part, "drawing", "二维码位置" if tail == "二维码位置" else ""
    if part and re.fullmatch(r"BOM(?:多阶)?(?:材料用量清单|清单|表)?|多阶材料用量清单|物料清单", tail):
        return part, "bom", ""
    if part and tail in {"规格", "规格书", "SPEC", "尺寸", "LCDA尺寸", "LCD尺寸", "外形尺寸"}:
        return part, "spec", tail

    if tail in {"OTP烧录", "OTP烧录概览", "OTP烧录全流程"}:
        return part, "otp", ""
    otp_detail = tail.removeprefix("OTP烧录").removeprefix("的")
    if tail.startswith("OTP烧录") and otp_detail in _INSTRUCTION_SECTIONS:
        return part, "otp", otp_detail
    if not part and old_kind == "otp" and q in _INSTRUCTION_SECTIONS:
        return old_part, "otp", q
    if q in {"SOP", "SOP有哪些", "有哪些SOP"}:
        return "", "sop", ""
    if q in {"LCD大板", "LCD大板来料检验指引", "LCD大板来料检验"}:
        return "", "lcd", ""
    if old_kind == "lcd" and q in {"异常反馈", "来料检验"}:
        return "", "lcd", "异常反馈" if q == "异常反馈" else ""
    if q == "来料检验":
        return "", "incoming_inspection", ""
    return None


def _table_cells(line):
    if not line.startswith("|") or not line.endswith("|"):
        return ()
    return tuple(cell.strip().replace(r"\n", "\n") for cell in line[1:-1].split("|"))


def control_revision(title, markdown):
    """Confirm the file name against the revision printed in the control-plan header."""
    header = re.search(r"控制计划编号\s*/\s*版次\s*[:：]\s*(HBW-[A-Z0-9-]+-\d{3})\s+([A-Z]\d+)\s*\|",
                       markdown[:4000], re.I)
    if header and re.match(re.escape(header[1]) + r"\s+" + re.escape(header[2]) + r"(?!\d)", title, re.I):
        return header[2].upper()
    return ""


def control_preview(markdown):
    """Show process names and checks from the first rows, without guessing merged cells."""
    rows = []
    for line in markdown.splitlines():
        cells = _table_cells(line.strip())
        if len(cells) < 11 or not cells[0].isdigit():
            continue
        labels = [s for s in (cells[1], cells[6], cells[8]) if s not in {"", "-", "NaN"}]
        if len(labels) >= 2 and cells[1] not in {"", "-", "NaN"}:
            rows.append(" · ".join(labels).replace("\n", " "))
        if len(rows) == 3:
            break
    return "\n".join(rows)


def control_values(markdown, field):
    """Read exact control-plan rows. Do not borrow similar measurement names."""
    process = ""
    values = []
    for line in markdown.splitlines():
        cells = _table_cells(line.strip())
        if len(cells) < 11:
            continue
        if cells[0].isdigit() and cells[1] not in {"", "-", "NaN"}:
            process = cells[1]
        if cells[6] == field and cells[10] not in {"", "NaN", "-"}:
            values.append((process, cells[10].replace("\n", "；")))
    return list(dict.fromkeys(values))


def instruction_sections(markdown, sheet_name):
    """Extract only the selected sheet, never combining steps from other tabs."""
    sheet = re.search(r"^##[ \t]+" + re.escape(sheet_name) + r"[ \t]*\n(.*?)(?=^##[ \t]|\Z)", markdown, re.M | re.S)
    if not sheet:
        return {}
    sections = {name: [] for name in _INSTRUCTION_SECTIONS}
    indexes = []
    for line in sheet[1].splitlines():
        cells = _table_cells(line.strip())
        steps = [i for i, v in enumerate(cells) if re.fullmatch(r"步骤\d+", v)]
        if steps:
            indexes = steps
            continue
        if indexes and cells:
            sections["作业步骤"].extend(cells[i] for i in indexes if i < len(cells) and cells[i] not in {"", "NaN", "-"})
            indexes = []
        for cell in cells:
            heading, _, text = cell.partition("\n")
            for label, marker in (("重点管理", "重点管理"), ("注意事项", "注意事项"), ("点检记录", "点检项目"), ("异常反馈", "异常反馈")):
                if marker in heading and text.strip() and (label != "重点管理" or sheet_name == "阻抗量测"):
                    # Preserve work-instruction numbering without rendering dotted
                    # clause prefixes as hostnames in the reply.
                    text = re.sub(r"\n[ \t\u00a0]+(?![ \t\u00a0\d])", "", text)
                    clauses = re.sub(r"(?m)^([6789]\.\d+)\.?[ \t]*(?=[\u4e00-\u9fff]|IPQC)", r"第\1条 ", text.strip())
                    sections.setdefault(label, []).append(clauses)
    return {label: list(dict.fromkeys(values)) for label, values in sections.items()}


def five_why_summary(markdown, detail):
    """Extract the approved method and its ordered table directly from the current document."""
    principles = re.search(r"(?ms)^##\s*2\.1\s*基本原则\s*\n(.*?)(?=^#|\Z)", markdown)
    process = re.search(r"(?ms)^##\s*2\.2\s*标准流程\s*\n(.*?)(?=^#|\Z)", markdown)
    if not principles or not process:
        return ""
    points = [line.lstrip("*- ").strip() for line in principles[1].splitlines()
              if line.startswith(("* ", "- "))]
    rows = [_table_cells(line) for line in process[1].splitlines()]
    steps = [r for r in rows if len(r) >= 3 and r[0].isdigit()]
    if not points or [r[0] for r in steps] != [str(i) for i in range(1, 11)]:
        return ""
    parts = []
    if detail != "标准流程":
        parts.append("基本原则\n" + "\n".join("• " + item for item in points))
    if detail != "基本原则":
        parts.append("分析流程\n" + "\n".join(f"{n}、{topic}｜{output}" for n, topic, output, *_ in steps))
    return "\n\n".join(parts)


def document_version(title, markdown, indexed=""):
    """Read explicit version fields, keeping a cited training source separate from its commentary."""
    header = unicodedata.normalize("NFKC", (markdown or "")[:1600])
    versions = set(re.findall(r"(?m)^[ \t]*(?:版本号?|版次)\s*:\s*([A-Z]\d+(?:\.\d+)*)\b", header))
    if indexed:
        versions.add(indexed)
    if title.upper().startswith("HBW-"):
        for line in header.splitlines():
            cells = [c for c in _table_cells(line) if c and c not in {"NaN", "-"}]
            for name, value in zip(cells, cells[1:]):
                if name in {"版次", "版本", "版本号"} and re.fullmatch(r"[A-Z]\d+", value):
                    versions.add(value)
        number = control_revision(title, header)
        if number:
            versions.add(number)
    if len(versions) > 1:
        return "版本冲突，待文控核对"
    if versions:
        return versions.pop()
    basis = re.search(r"基于《[^《》\n]*?(V\d+(?:\.\d+)+)[^《》\n]*\.pptx》", header, re.I)
    return f"本文件未标明（原课件 {basis[1]}）" if basis else "待确认"


# Applicability confirmed on 2026-12-18 for these revisions and engineering headers only.
# Do not infer a model release from a similar title or a later revision.
_SIP_APPLICABILITY = {
    "HBW-PZ-LCM-SIP-142": ("140025D", "A0", "外观检验"),
    "HBW-PZ-LCM-SIP-143": ("140025D", "A0", "电测"),
}


def confirmed_sip_model(row):
    title = row["title"]
    code = title.split(maxsplit=1)[0] if title.strip() else ""
    if code not in _SIP_APPLICABILITY or row["document_code"] != code:
        return ""
    model, revision, topic = _SIP_APPLICABILITY[code]
    header = unicodedata.normalize("NFKC", (row["markdown"] or "")[:1600])
    if (topic not in title or document_version(title, header) != revision
            or row["document_version"] not in ("", None, revision)):
        return ""
    projects = re.findall(r"工程名\s*:\s*([^|\n]+?)\s+文件编号\s*:\s*([^\s|]+)", header)
    models = re.findall(r"(?m)^\|\s*产品型号\s*\|\s*(?:NaN\s*\|\s*)?([^|\n]+)", header)
    if len(projects) != 1 or len(models) != 1:
        return ""
    project, number = projects[0]
    if (number != code or re.sub(r"\s+", "", project) != f"{model}LCM段{topic}SIP"
            or not re.fullmatch(r"LB\(联宝\)通用(?:型号)?标准", models[0].strip())):
        return ""
    return model


def failure_mode_topics(markdown):
    topics = []
    column = None
    for line in markdown.splitlines():
        cells = _table_cells(line.strip())
        if not cells:
            column = None
        elif "不良项目" in cells and "可能导致原因" in cells:
            column = cells.index("不良项目")
        elif column is not None and len(cells) > column and cells[0].isdigit():
            value = " ".join(cells[column].split())
            if value not in {"", "NaN", "-"} and len(value) <= 40:
                topics.append(value)
    return list(dict.fromkeys(topics))


def prism_summary(markdown):
    section = re.search(r"(?ms)^#+[ \t]*(?:\d+\.\d+\s*)?PRIS四阶段\s*\n(.*?)(?=^#|\Z)", markdown)
    if not section:
        return ""
    rows = [_table_cells(line) for line in section[1].splitlines()]
    rows = [r for r in rows if len(r) >= 3 and re.match(r"^[PRIS][:：]", r[0])]
    if [r[0][0] for r in rows] != list("PRIS"):
        return ""
    result = [f"{name}：{content}。输出：{output}" for name, content, output, *_ in rows]
    timing = re.search(r"(?m)^复盘时间分配[：:].{1,100}$", markdown)
    if timing:
        result.append(timing[0])
    return "\n".join(result)


def screw_criteria(markdown):
    """Only extract a bounded inspection table ending in a method and severity."""
    matches = re.findall(r"(?ms)^(?:螺丝孔|螺纹孔)检验[ \t]+(?:螺丝孔|螺纹孔)不良[ \t]*\n"
                         r"((?:(?!^##).){1,500}?)^(目视|实测)[ \t]+(严重缺陷|次要缺陷|致命缺陷|MA|MI|CR)[ \t]*$",
                         markdown)
    if len(matches) != 1:
        return ""
    body, method, severity = matches[0]
    numbers = re.findall(r"(?m)^(\d+)[.、]", body)
    if not numbers or numbers != [str(i) for i in range(1, len(numbers)+1)]:
        return ""
    prefix = markdown[:markdown.index(body)]
    pages = re.findall(r"(?m)^## 第\s*(\d+)\s*页", prefix)
    location = "第" + pages[-1] + "页 · " if pages else ""
    lines = re.sub(r"(?m)^(\d+)[.、]\s*", r"\1、", body.strip()).replace("\n，", "，")
    return f"{location}{method} · {severity}\n{lines}"


def inspection_overview(pages):
    """Extract labelled rows only from the numbered SIP inspection-table layout."""
    rows = []
    cited = set()
    sampling = []
    started = False
    current = None
    for page, body in pages.items():
        if not started:
            sampling_lines = re.findall(r"(?m)^5\.4\.\d+[ \t]+([^\n]{1,95})$", body)
            if sampling_lines:
                sampling.extend(sampling_lines)
                cited.add(page)
            heading = re.search(r"序号\s+项目\s+标准\s+检验方法\s+缺陷种类", body)
            if not heading:
                continue
            started = True
            body = body[heading.end():]
        # Keep each complete clause attached to its own section, including wrapped conditions.
        stop = re.search(r"(?m)^(?:6[.、]\s*参考|7[.、]\s*使用表单)", body)
        if stop:
            body = body[:stop.start()]
        body = re.sub(r"(?m)^(\d{1,2})\s*\n(?=[A-Z\u4e00-\u9fff])", r"\1 ", body)
        for line in body.splitlines():
            line = line.strip()
            if not line or "文件名称 文件编号" in line or "HBW-" in line or "禁止未经授权" in line:
                continue
            match = re.fullmatch(r"(\d{1,2})[ \t]+([A-Z\u4e00-\u9fff]{2,12})(?:[ \t]+(.*))?", line)
            if match:
                current = []
                rows.append((int(match[1]), match[2], current))
                line = match[3] or ""
            if current is not None and line:
                cited.add(page)
                current.append(line)
        if stop:
            break
    if not 4 <= len(rows) <= 20 or [n for n, _, _ in rows] != sorted({n for n, _, _ in rows}):
        return "", set()
    lines = ["检验项目：" + "、".join(name for _, name, _ in rows)]
    if sampling:
        lines.append(" ".join(sampling))
    for _, name, body in rows:
        if body and re.fullmatch(r"[（(][^()（）]{1,16}[）)]", body[0]):
            name += body[0]
        clauses = re.split(r"(?m)^\d+[ \t]*[.、](?!\d)", "\n".join(body))
        complete = []
        for clause in clauses:
            text = re.sub(r"(?<=[A-Z])\n(?=[A-Z])", " ", clause.strip())
            text = re.sub(r"\n[ \t]*", "", text)
            text = re.sub(r"(?:目视|实测)\s*(?:MA|MI|CR|严重缺陷|次要缺陷)$", "", text).strip()
            text = re.sub(r"不\s*接\s*受", "不接受", text)
            text = re.sub(r"(?<=[。；])公式[：:].*", "", text)
            # Do not complete an unfinished next sentence at the end of a converted row.
            if not re.search(r"[。；;.]$|接受$|不合格$|图纸为准[）)]?$", text) and "。" in text:
                text = text[:text.rfind("。") + 1]
            if not 4 <= len(text) <= 220 or not re.search(r"接受|不合格|按图纸|依图纸|图纸为准|符合|依样品|MAX-MIN", text):
                continue
            if not re.search(r"[。；;.]$|接受$|不合格$|图纸为准[）)]?$", text):
                continue
            complete.append(re.sub(r"(?<=[\u3400-\u9fff])\.(?=（|$)", "。", text))
        if complete:
            lines.append(f"• {name}：" + " ".join(complete))
    text = "\n".join(lines)
    if len(lines) < 5 or len(text) > 1600:
        return "", set()
    return text + "\n以上为条款摘录，回复“原文”核对整表和适用条件。", cited
