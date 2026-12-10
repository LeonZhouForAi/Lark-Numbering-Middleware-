"""Bounded navigation for controlled quality documents and short follow-ups."""
from __future__ import annotations

import re
import unicodedata

from .report_draft import references_attachment
from .store import quality_part_numbers


_SIP_DETAILS = {
    "电测": "电测", "缺陷判定": "缺陷判定", "点缺陷": "点缺陷",
    "外观": "外观", "IR孔": "IR孔", "透过率": "透过率",
    "不能都给": "全部判定项目", "都给": "全部判定项目", "全部": "全部判定项目",
}
_DRAWING_DETAILS = {"二维码位置", "贴附精度", "绑定精度", "精度尺寸", "精度尺寸是什么", "位置"}
_INSTRUCTION_SECTIONS = ("作业步骤", "注意事项", "点检记录", "异常反馈")


def quality_lookup(question, previous=()):
    """Return a typed (part, intent, detail) tuple; never store free-form messages."""
    if not question or len(question) > 120 or references_attachment(question):
        return None
    normalized = unicodedata.normalize("NFKC", question).strip(" ?？。！!").upper()
    q = re.sub(r"\s+", "", normalized)
    if re.search(r"审核|审查|评审|生成|撰写|编写|制作|修改|刚上传|这份附件", q):
        return None
    file_request = re.fullmatch(r"(.{3,90}?)调出附件", q)
    if file_request and "CHECK" in file_request[1] and "SHEET" in file_request[1]:
        return "", "check_sheet", file_request[1]
    parts = quality_part_numbers(question)
    if len(parts) > 1:
        return None
    part = next(iter(parts), "")
    old_part, old_kind, old_detail = previous or ("", "", "")
    tail = re.sub(r"(?:LCM-)?(?:HJR)?[0-9]{6}D?(?![A-Z0-9])", "", normalized)
    tail = re.sub(r"\s+", "", tail)
    tail = re.sub(r"^(?:我想知道|请问|请你|请|帮我|那|有关|关于|给我|查询|查找|查一下)*", "", tail)
    tail = re.sub(r"^(?:型号|机型)?的?", "", tail)
    tail = re.sub(r"(?:罗列给我|列出来|列出|有哪些|有什么|的?资料|呢)+$", "", tail)

    if part and not tail:
        return part, "model", ""
    if part and tail in {"QCP", "CP", "CONTROLPLAN", "控制计划"}:
        return part, "control", ""
    if (part or (old_part and old_kind == "model")) and re.fullmatch(
        r"(?:LCM段?)?电测(?:作业指导书|流程|作业步骤)?", tail
    ):
        return part or old_part, "model_sip", "电测"
    if ("联宝" in q or re.search(r"(?<![A-Z0-9])LB(?![A-Z0-9])", question, re.I)) and "SIP" in q and not part:
        return "", "lb_sip", ""
    if part and "SIP" in tail:
        detail = next((value for term, value in _SIP_DETAILS.items() if term in tail and term != "电测"), "")
        return part, "model_sip", ("电测" if "电测" in tail else "") + (f"/{detail}" if detail else "")
    if not part and old_kind in {"model_sip", "lb_sip"} and q in _SIP_DETAILS:
        label = _SIP_DETAILS[q]
        pieces = [p for p in old_detail.split("/") if p and p != label] + [label]
        # Keep the last four known topic labels, not the raw conversation.
        return old_part, old_kind, "/".join(pieces[-4:])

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
    if part and re.fullmatch(r"BOM(?:多阶)?(?:材料用量清单|清单|表)?", tail):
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
            for label, marker in (("注意事项", "注意事项"), ("点检记录", "点检项目"), ("异常反馈", "异常反馈")):
                if marker in heading and text.strip():
                    # Preserve work-instruction numbering without rendering dotted
                    # clause prefixes as hostnames in the reply.
                    clauses = re.sub(r"(?m)^([789]\.\d+)\.?[ \t]*(?=[\u4e00-\u9fff])", r"第\1条 ", text.strip())
                    sections[label].append(clauses)
    return {label: list(dict.fromkeys(values)) for label, values in sections.items()}
