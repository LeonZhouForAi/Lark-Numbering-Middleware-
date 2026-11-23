"""Text-only 8D drafts: preserve supplied records, never infer business facts."""

import re


REPORT_HELP = (
    "可以根据你直接输入的异常情况整理 8D 报告草稿，无需上传附件。"
    "请在同一条消息写明现象、发现环节和已知数据，再加「生成8D报告」。"
    "缺项标为待补充，根因和效果未确认则待验证，草稿需人工核对。\n"
    "也可以问我公司已收录的财务、采购、行政人事、品质和 IE 制度与标准；"
    "需要用已有文件分析时，发送「附件怎么用」。"
)
REPORT_NEEDS_FACTS = (
    "请输入异常情况，与「生成8D报告」放在同一条消息，无需上传附件。"
    "请写出实际现象，可附产品编号、发现环节、数量或批次；不知道的先留空。"
)

_ACTION = r"(?:生成|起草|拟写|撰写|编写|写|制作|做|给出|出具|出|输出|整理)"
_REPORT = r"(?:8\s*[dD]\s*)?报告(?:草稿|初稿)?"
_HELP = re.compile(
    rf"(?:请问|你好)?(?:你(?:们)?)?(?:会不会|会|能不能|能|可不可以|可以|是否支持|支持)"
    rf"(?:帮我)?{_ACTION}(?:一份|一版|一个|份)?{_REPORT}(?:吗|么|不)?"
    rf"|(?:请问)?(?:你)?(?:有没有|有无|有){_ACTION}{_REPORT}(?:的)?功能(?:吗|么)?"
)
_SEP = "，,；;。！!？?：:\n"
_DRAFT = re.compile(
    rf"(?:^|[{_SEP.replace('：:', '')}])\s*(?P<command>(?:(?:请问|请你|请|帮我|给我|麻烦你|麻烦|需要|需|想要|想|要|能否)\s*){{0,3}}"
    rf"(?:{_ACTION}\s*(?:一份|一版|一个|份|个)?\s*|(?:需要|需)\s*(?:一份|一版)?\s*)"
    rf"8\s*[dD]\s*(?:报告)?\s*(?:草稿|初稿)?(?:吧|一下|就行)?)\s*(?=$|[{_SEP}])"
)
_UPLOAD_ORIGIN = r"(?:刚(?:才|刚)上传(?:的)?|我(?:刚刚?|已经|已)?上传的)"
_ATTACHMENT_LABEL = rf"(?:已上传的?|上传的|当前|本次(?:上传的)?|这(?:些|份|个)|{_UPLOAD_ORIGIN})"
_ATTACHMENT_REFERENCE = re.compile(
    rf"(?P<excluded>不要|无需|不必|不需要|不用|别|勿|不)?\s*"
    rf"(?:(?:(?:使用|用|根据|结合|基于|参考|按|读取|看)\s*)?{_ATTACHMENT_LABEL}附件"
    rf"|(?:使用|用|根据|结合|基于|参考|按|读取|看)\s*(?:附件|{_UPLOAD_ORIGIN})|{_UPLOAD_ORIGIN})"
)
_FIELD_NAMES = (
    ("发生时间", "发生日期"),
    ("批次", "生产批次", "批号"),
    ("检验总数", "检测总数", "抽检总数", "样本量"),
    ("影响范围", "涉及范围"),
)
_MEANING_QUESTION = re.compile(r"(?:这个|该)(?:要求|说法|术语|词)(?:是)?什么(?:意思|含义)")
_COURTESY_ONLY = re.compile(r"(?:谢谢(?:你)?|谢了|辛苦了|麻烦了)")


def parse_report_request(question: str) -> tuple[str, str] | None:
    """Recognize a standalone drafting command or a report capability question."""
    text = question.strip()
    first_clause = re.split(r"[，,；;。！!？?\n]", text, maxsplit=1)[0]
    asks_capability = _HELP.fullmatch(re.sub(r"\s+", "", first_clause)) is not None
    command = _DRAFT.search(text)
    if not command:
        return ("help", "") if asks_capability else None
    if any(not reference["excluded"] for reference in _ATTACHMENT_REFERENCE.finditer(text)):
        return None
    left = text[len(first_clause) if asks_capability else 0:command.start("command")].strip(_SEP + " \t")
    right = text[command.end("command"):].strip(_SEP + " \t")
    if _MEANING_QUESTION.search(right):
        return None
    return "draft", "\n".join(part for part in (left, right) if part and not _COURTESY_ONLY.fullmatch(part))


def render_report_draft(record: str) -> str:
    record = record.translate(str.maketrans({"<": "＜", ">": "＞"}))
    # A comma between digits may be a thousands separator; copy it as-is.
    clauses = re.split(r"[，；;。\n]|(?<!\d),|,(?!\d)", record)
    fields = []
    for names in _FIELD_NAMES:
        label = re.compile(rf"\s*(?:{'|'.join(names)})\s*[:：=]\s*(.+)")
        values = {match[1].strip() for clause in clauses if (match := label.fullmatch(clause))}
        value = next(iter(values)) if len(values) == 1 else "待补充"
        fields.append(f"{names[0]}：{value or '待补充'}")
    return "\n".join((
        "8D 报告草稿｜待人工核对",
        "仅整理本条消息提供的记录；未提供的字段不推算，未验证的结果不认定。",
        "",
        "D1 团队与分工：负责人、成员及职责待补充。",
        "D2 问题描述（员工输入，未复核）：",
        *(f"  {line}" for line in record.splitlines()),
        *(f"  {field}" for field in fields),
        "D3 临时围堵：隔离范围、措施、责任人和执行结果待补充；建议先确认受影响批次。",
        "D4 根因分析：根因：待验证；分析过程和验证证据待补充。",
        "D5 永久纠正措施：措施方案、责任人、完成期限和批准记录待补充。",
        "D6 实施与效果验证：实施记录、验证条件和样本量待补充；验证结果：待补充。",
        "D7 防止再发：标准更新、培训与横向排查情况待补充。",
        "D8 结案：结案条件、审批人及日期待补充；本草稿不表示已结案。",
    ))
