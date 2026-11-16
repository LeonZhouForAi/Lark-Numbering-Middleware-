import pytest

from feishu_rag.rag import RagService


class EmptyStore:
    def __init__(self):
        self.calls = []

    def search(self, question, **options):
        self.calls.append(question)
        return []


class NoModel:
    def complete_json(self, *args, **options):
        raise AssertionError("指引不应调用模型")


@pytest.mark.parametrize("question", [
    "品质方面可以问什么", "品质相关的有什么", "我可以问哪些品质问题？",
    "有哪些品质相关的资料", "品质部有什么资料", "质量方面能查什么",
    "品质问题怎么问", "请问品质方面我可以了解什么", "品质指引",
    "你知道哪些品质相关内容",
])
def test_quality_guide_is_direct_and_lists_grounded_topics(question):
    store = EmptyStore()
    answer = RagService(store, NoModel()).answer(question)
    assert "品质方面" in answer.text
    assert all(topic in answer.text for topic in ("POL", "IQC", "IPQC", "OQC", "控制计划", "可靠性"))
    assert "POL 检查环境" in answer.text
    assert store.calls == []
    assert answer.citations == []


@pytest.mark.parametrize("question", [
    "品质异常怎么处理", "品质部的作用是什么", "POL检查环境是什么",
    "品质检验有哪些步骤", "品质部有哪些人员", "品质控制计划有什么要求",
])
def test_quality_business_questions_are_not_replaced_by_guide(question):
    store = EmptyStore()
    answer = RagService(store, NoModel()).answer(question)
    assert store.calls
    assert "品质方面" not in answer.text
