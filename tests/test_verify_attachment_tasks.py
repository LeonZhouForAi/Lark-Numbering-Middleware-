import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from feishu_rag.store import IndexStore


def verifier():
    path = Path(__file__).resolve().parents[1] / "scripts" / "verify_attachment_tasks.py"
    spec = importlib.util.spec_from_file_location("verify_attachment_tasks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verification_uses_temporary_backup_and_leaves_source_untouched(tmp_path, monkeypatch, capsys):
    module = verifier()
    source = tmp_path / "rag.sqlite3"
    IndexStore(source).close()
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    llm_calls = []

    class LLM:
        def __init__(self, *args, **kwargs):
            pass

        def complete_json(self, *args, **kwargs):
            llm_calls.append(kwargs)
            return {"recorded_information": ["合成验证记录"], "historical_reference": [],
                    "hypotheses": [], "recommendations": ["建议复测"], "missing_information": ["缺少条件"],
                    "draft_markdown": "## 合成验证\n不是业务结论。"}

    monkeypatch.setattr(module, "DeepSeekClient", LLM)
    monkeypatch.setattr(module.Settings, "from_env", lambda: SimpleNamespace(
        deepseek_api_key="synthetic", deepseek_base_url="unused", deepseek_model="unused"))
    monkeypatch.setattr("sys.argv", ["verify", "--db", str(source), "--real-model"])
    module.main()
    output = json.loads(capsys.readouterr().out)
    assert output["source_opened_read_only"] and output["synthetic_task_only"]
    assert output["feishu_inbound"] == "not_tested"
    assert len(llm_calls) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert not source.with_suffix(".attachments.sqlite3").exists()


def test_real_model_requires_explicit_flag(tmp_path, monkeypatch):
    module = verifier()
    source = tmp_path / "rag.sqlite3"
    IndexStore(source).close()
    monkeypatch.setattr("sys.argv", ["verify", "--db", str(source)])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
