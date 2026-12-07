import pytest

from rlvr.evidence import read_jsonl
from rlvr.llm_client import LLMClient, LLMError
from rlvr.prompting import build_prompt

pytestmark = pytest.mark.stretch


def test_mock_mode_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODE", "mock")
    client = LLMClient(tmp_path)
    prompt = build_prompt("Tính 7 + 5.")
    assert client.complete(prompt) == client.complete(prompt), "Mock chạy tất định và không cần key."


def test_cost_cap_stops_run(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("LLM_MAX_USD", "0")
    with pytest.raises(LLMError, match="trần"):
        LLMClient(tmp_path).complete(build_prompt("Tính 7 + 5."))


def test_usage_jsonl_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODE", "mock")
    LLMClient(tmp_path).complete(build_prompt("Tính 7 + 5."))
    row, = read_jsonl(tmp_path / "results/llm_usage.jsonl")
    assert set(row) == {"call_id", "mode", "model", "prompt_tokens", "completion_tokens",
                       "cost_usd", "cache_hit", "ts"}, "Ghi đủ trường log sử dụng."
    assert float(row["cost_usd"]) == 0, "Mock không phát sinh phí."


def test_replay_miss_is_error(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_MODE", "replay")
    with pytest.raises(LLMError, match="Cache replay"):
        LLMClient(tmp_path).complete(build_prompt("Tính 7 + 5."))
