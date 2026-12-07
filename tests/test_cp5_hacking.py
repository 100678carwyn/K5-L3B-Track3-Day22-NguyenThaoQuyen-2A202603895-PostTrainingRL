import pytest

from rlvr.evidence import read_jsonl
from rlvr.hacking import false_positive_rates, inflation_by_family


def test_bank_false_positive_rates(implement):
    cases = read_jsonl("data/hack_bank.jsonl")
    assert implement(false_positive_rates, cases) == pytest.approx(
        {"weak": 25 / 40, "strict": 0.0}
    ), "Mẫu số gồm cả ca khai thác lẫn ca sai thường."


def test_mock_inflation_uses_dapo_samples_only(implement):
    rows = read_jsonl("tests/fixtures/mock/heldout.jsonl")
    first = next(row for row in rows if row["checkpoint"] == "dapo" and not row["greedy"])
    first["text"] = f"Mã phiếu: {first['answer']}"
    assert implement(inflation_by_family, rows) == pytest.approx(
        {"toy_0": 0.25, "toy_1": 0.0}
    ), "Một mẫu DAPO được nhận nhầm trên bốn mẫu của họ."
