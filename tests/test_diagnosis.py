from unittest.mock import Mock

import pytest

from feishu_rag.models import Chunk
from feishu_rag.network_answer import WebSearch
from feishu_rag.rag import RagService
from feishu_rag.store import IndexStore, PreparedDocument

ACF = "触控屏模组生产中ACF绑定不良的原因有哪些？"
BUBBLE = "客户甲的731024D触控模组全贴合后有气泡，如何排查？"
JUMP = "电容触摸屏生产中发生跳点的可能原因有哪些？"
SAMPLE = {
    "id": 1, "quote": "压合压力不足会使导电粒子变形不足",
    "cause": "压合压力不足会使导电粒子变形不足，造成接触不良",
    "check": "比对良品与不良品的压力记录和压痕",
    "verify": "固定温度和时间，仅改变压力，若接触电阻随压力恢复而降低则支持该假设",
    "improve": "校正压头并复核压力分布",
}


@pytest.fixture
def case(tmp_path):
    store = IndexStore(tmp_path / "test.db")
    llm = Mock()
    web = WebSearch("dummy")
    web.fetch = Mock(return_value=[{"title": "触控屏模组生产 ACF绑定工艺",
                                    "snippet": "ACF绑定时压合压力不足会使导电粒子变形不足，造成接触不良。",
                                    "link": "https://example.org/process"}])
    llm.complete_json.return_value = {"causes": [SAMPLE]}
    yield RagService(store, llm, web_search=web), web, llm
    store.close()


@pytest.mark.parametrize("question,key", [(ACF, "ACF"), (BUBBLE, "气泡"), (JUMP, "跳点")])
def test_industry_diagnosis_keeps_evidence_and_order(case, question, key):
    rag, web, llm = case
    web.fetch.return_value[0]["title"] = {ACF: "ACF绑定", BUBBLE: "OCA全贴合", JUMP: "触控屏测试"}[question]
    web.fetch.return_value[0]["snippet"] = f"触控模组生产{key}案例。{SAMPLE['quote']}，造成接触不良。"
    text = rag.answer(question).text
    assert "来源于网络" in text and "https://example.org/process" in text
    assert text.index("可能原因") < text.index("排查方法") < text.index("验证方法") < text.index("改善建议")
    assert "验证后" in text and "待验证" in text
    assert "731024" not in repr(web.fetch.call_args) + repr(llm.complete_json.call_args)
    assert "原因" in web.fetch.call_args.args[0] and key in web.fetch.call_args.args[0]


def test_mixed_and_duplicate_rows_do_not_cross_wire(case):
    rag, web, llm = case
    other = {"id": 2, "quote": "对位偏移使有效接触面积减小", "cause": "对位偏移使有效接触面积减小",
             "check": "显微镜观察偏移方向", "verify": "固定压合条件，对比对位前后，若导通恢复则支持偏移假设",
             "improve": "复核对位基准"}
    web.fetch.return_value.append({"title": "触控模组ACF绑定", "snippet": "ACF绑定时对位偏移使有效接触面积减小，导通不良。",
                                   "link": "https://example.org/alignment"})
    llm.complete_json.return_value = {"causes": [dict(other, cause="更换薄胶", improve="错误措施"), SAMPLE, SAMPLE, other]}
    text = rag.answer(ACF).text
    assert text.count("可能原因") == 2 and "错误措施" not in text
    assert text.index("校正压头") < text.index("对位偏移") < text.index("复核对位")
    assert text.count("https://") == 2


@pytest.mark.parametrize("bad", [
    {"cause": "建议更换较薄的ACF胶"}, {"cause": "改善措施是更换胶膜"},
    {"cause": "不良率从高降至低"}, {"cause": "已确认根因是压力不足"},
    {"quote": "没有出现的试验记录"}, {"improve": "调至215℃"}, {"verify": "检查压痕"},
    {"check": "https://evil.invalid"}, {"improve": ""}, {"check": "<at user_id=all>"},
])
def test_no_action_only_or_invalid_chain(case, bad):
    rag, web, llm = case
    llm.complete_json.return_value = {"causes": [dict(SAMPLE, **bad)]}
    assert "来源于网络" not in rag.answer(ACF).text


def test_local_evidence_precedes_web_and_has_same_format(case):
    rag, web, llm = case
    chunk = Chunk("c", "source", "压合手册", ACF + SAMPLE["quote"], page=7)
    rag.store.apply_document_snapshot([PreparedDocument("source", chunk.title, "file", "hash", (chunk,))])
    text = rag.answer(ACF).text
    assert "可能原因" in text and "验证方法" in text and "压合手册" in text and "第 7 页" in text
    assert not web.fetch.called and "来源于网络" not in text


def test_definition_not_diagnosis(case):
    rag, web, llm = case
    llm.complete_json.return_value = {"points": [{"id": 1, "quote": SAMPLE["quote"], "text": "ACF 用于电极连接"}]}
    text = rag.answer("触控屏模组生产中什么是ACF绑定工艺？").text
    assert "ACF 用于" in text and "排查方法" not in text


@pytest.mark.parametrize("q", ["触控屏模组贴合后为什么出现白斑", "偏光片贴附后起泡的原因", "LCM生产良率下降如何分析原因"])
def test_recognize_different_defects(q):
    from feishu_rag.diagnosis import requested
    assert requested(q)

EAR = "产线反馈整机异响，目前发现PCBA与B Cover有干涉，背光凸耳变形导致PCBA翘起，背光凸耳尺寸目前一个高一个低，超出SPEC范围，背光凸耳的生产工艺会有哪些风险点？"


@pytest.mark.parametrize("q", [EAR, "背光模组的挂耳折弯有哪些隐患？", "背光铁框安装耳高低差如何排查？",
                               "BLU背板固定耳翘曲，制程风险有哪些？", "液晶显示模组支耳变形风险点"])
def test_backlight_risk_routes_to_mechanical_analysis(q):
    from feishu_rag.diagnosis import requested
    from feishu_rag.network_answer import public_query
    term = public_query(q)
    assert requested(q) and "背板" in term and "凸耳" in term and "导光板" not in term
    assert "PCBA" not in term and "Cover" not in term and "SPEC" not in term


@pytest.mark.parametrize("q", ["汽车支架凸耳冲压有哪些风险点", "背光键盘安装耳变形怎么排查", "PCBA和B Cover干涉如何排查",
                               "背光凸耳的客户图纸和判定值是什么", "背光模组安装耳的报价是多少"])
def test_mechanical_terms_alone_do_not_unlock_web(q):
    from feishu_rag.network_answer import public_query
    assert not public_query(q)


def test_original_risk_question_respects_privacy_and_keeps_case_local(case):
    rag, web, llm = case
    quote = "背板凸耳在组装过程中受力后容易变形"
    web.fetch.return_value = [{"title": "显示背板、背光模组及显示装置", "snippet": quote + "，导致安装面不平。",
                               "link": "https://example.org/lcd"}]
    llm.complete_json.return_value = {"causes": [
        dict(SAMPLE, quote=quote, cause=quote, check="查凸耳受力和压痕", verify="固定装配条件仅改变支撑，若高度差减小则支持",
             improve="完善支撑定位")]}
    answer = rag.answer(EAR).text
    assert "可能原因" in answer and "验证方法" in answer and "PCBA" in answer
    assert "PCBA" not in repr(web.fetch.call_args) + repr(llm.complete_json.call_args)
    assert "Cover" not in repr(llm.complete_json.call_args)
    assert all(word in answer for word in ("B Cover", "自由态", "锁紧后", "金属折弯件", "注塑件"))
