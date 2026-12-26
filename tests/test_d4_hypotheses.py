from unittest.mock import Mock, patch

import pytest

from feishu_rag import company_8d as report
from feishu_rag.llm import AdviceTimeout
from feishu_rag.rag import RagService
from feishu_rag.report_document import parse_document_request


CASE = "T736（HJR132010D）客户端实验室反馈亮点不良*1pcs"
ROW = {"cause": "光学膜片异物造成局部散射", "test": "比较侧光下异物与亮点位置是否重合"}


def generate(response):
    request = parse_document_request(CASE + "，生成8D报告")
    model = Mock()
    model.complete_json.return_value = response
    with patch.object(report, "render", return_value=b"draft") as renderer:
        _, notice = report.draft(request, [], [], model, RagService._unsafe_report_text)
    assert model.complete_json.call_count == 1
    assert "hypotheses" in model.complete_json.call_args.args[0]
    assert "不罗列机理" not in model.complete_json.call_args.args[0]
    return renderer.call_args.kwargs["hypotheses"], notice


def test_model_proposes_pairs_without_changing_facts():
    pairs, notice = generate({"items": {}, "hypotheses": [ROW, ROW, dict(ROW, test="另一个建议")]})
    assert pairs == [(ROW["cause"], ROW["test"])]
    assert "待验证" in notice


@pytest.mark.parametrize("bad", [
    {"cause": "已确认根因为来料污染"}, {"test": "已验证改善有效"}, {"cause": "检验良率为98%"},
    {"cause": "建议更换光学膜片"}, {"test": "https://example.org"}, {"cause": "材料" * 60},
    {"test": ""}, {"cause": None}, {"test": "已排除膜片异物"},
])
def test_reject_entire_bad_pair(bad):
    pairs, _ = generate({"hypotheses": [dict(ROW, **bad)]})
    assert not pairs


def test_timeout_has_no_late_model_hypotheses():
    model = Mock()
    model.complete_json.side_effect = AdviceTimeout()
    req = parse_document_request(CASE + "，生成8D报告")
    with patch.object(report, "render", return_value=b"draft") as mock:
        _, text = report.draft(req, [], [], model, RagService._unsafe_report_text)
    assert not mock.call_args.kwargs["hypotheses"]
    assert "30 秒" in text and model.complete_json.call_count == 1
    assert len(report._inspection_hints(CASE)) >= 2
    assert not report._inspection_hints("异常待核实")


def test_confirmed_cause_takes_priority():
    llm = Mock()
    llm.complete_json.return_value = {"hypotheses": [ROW]}
    req = parse_document_request(CASE + "。已确认根因是装配受力。生成8D报告")
    with patch.object(report, "render", return_value=b"draft") as mock:
        report.draft(req, [], [], llm, RagService._unsafe_report_text)
    assert not mock.call_args.kwargs["hypotheses"]
    assert not report._inspection_hints("未发现亮点")



def test_short_case_prioritises_causes_single_request():
    model = Mock()
    model.complete_json.return_value = {"hypotheses": [ROW]}
    req = parse_document_request(CASE + "，生成8D报告")
    with patch.object(report, "render", return_value=b"draft"):
        report.draft(req, [], [], model, RagService._unsafe_report_text)
    prompt, payload = model.complete_json.call_args.args
    assert len(prompt) < 410 and payload == CASE and "hypotheses" in prompt
    assert model.complete_json.call_args.kwargs["advice_timeout"] == 30


def test_bright_point_workflow_does_not_copy_reference_counts_or_status():
    rows = report._bright_point_checks()
    assert len(rows) >= 4 and all(row[-1] == "待核对" for row in rows)
    assert all(term in str(rows) for term in ["像素", "背光", "贴合", "装配"])
    assert all(term not in str(rows) for term in ["20%", "已接收", "5片", "T736", "HJR"])
