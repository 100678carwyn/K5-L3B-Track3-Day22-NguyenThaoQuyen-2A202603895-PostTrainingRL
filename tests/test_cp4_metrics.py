import pytest

from rlvr.evidence import read_json, read_jsonl
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize


def test_pass_at_k_table(implement):
    expected = [(0, 0, 0), (0.25, 0.5, 1), (0.5, 5/6, 1), (0.75, 1, 1), (1, 1, 1)]
    for c, values in enumerate(expected):
        assert [implement(pass_at_k, 4, c, k) for k in (1, 2, 4)] == pytest.approx(values), "Kiểm tổ hợp n−c chọn k."


def test_bootstrap_seeded_ci(implement):
    fixture = read_json("tests/fixtures/cp4/bootstrap.json")
    assert implement(paired_bootstrap, fixture["a"], fixture["b"], fixture["families"]) == pytest.approx(
        fixture["expected"], abs=1e-9), "Dùng seed 2209 và phân vị nearest-rank."


def test_bootstrap_order_invariant(implement):
    fixture = read_json("tests/fixtures/cp4/bootstrap.json")
    inputs = [fixture[key] for key in ("a", "b", "families")]
    reversed_inputs = [dict(reversed(list(data.items()))) for data in inputs]
    assert implement(paired_bootstrap, *inputs) == implement(paired_bootstrap, *reversed_inputs), "Sắp ID và họ trước khi lấy mẫu."


def test_summary_separates_greedy_and_sampled(implement):
    rows = read_jsonl("tests/fixtures/mock/dev.jsonl")
    scored = [row | {"correct": int(row["text"] == f"Đáp số: {row['answer']}"), "formatted": True}
              for row in rows]
    summaries = implement(summarize, scored)
    for checkpoint, score in (("base", 0.25), ("grpo", 0.5), ("dapo", 0.75)):
        expected = {"pass_at_1": score, "pass_at_4": 1.0, "greedy_accuracy": 0.0, "format_rate": 1.0,
                    "truncation_rate": 0.0, "mean_length": 6.0}
        assert summaries[checkpoint] == expected | {"by_family": {"toy_0": expected, "toy_1": expected}}, (
            "Tách greedy khỏi pass@k, gộp cùng schema theo họ."
        )
