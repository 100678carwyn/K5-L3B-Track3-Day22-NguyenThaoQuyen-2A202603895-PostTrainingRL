from collections import Counter

import pytest

from rlvr.data import build_splits, expr_fingerprint, predict_zero_std, select_training_ids, zero_std_prob
from rlvr.evidence import read_json, read_jsonl, sha256, write_jsonl
from rlvr.prompting import prompt_hash
from rlvr.taskgen import HELDOUT_FAMILIES, generate_rows


def test_splits_disjoint(implement):
    rows = read_jsonl("tests/fixtures/cp1/tasks.jsonl")
    splits = implement(build_splits, rows, HELDOUT_FAMILIES)
    all_rows = [row for group in splits.values() for row in group]
    assert len(all_rows) == len(rows), "Giữ đủ bài từ ba split."
    for key in (lambda row: row["id"], lambda row: prompt_hash(row["prompt"]),
                lambda row: expr_fingerprint(row["expr"])):
        assert len({key(row) for row in all_rows}) == len(rows), "Không giao ID, prompt hoặc fingerprint."


def test_heldout_families_only(implement):
    rows = read_jsonl("tests/fixtures/cp1/tasks.jsonl")
    splits = implement(build_splits, rows, HELDOUT_FAMILIES)
    assert {r["family"] for r in splits["heldout"]} == set(HELDOUT_FAMILIES), "Tách hai họ held-out."
    assert {r["family"] for r in splits["train_pool"]}.isdisjoint(HELDOUT_FAMILIES), "Họ held-out không vào train."


def test_fingerprint_commutative(implement):
    assert implement(expr_fingerprint, "3*(4+7)") == implement(expr_fingerprint, "(7+4)*3"), "Sắp xếp toán hạng giao hoán."
    assert implement(expr_fingerprint, "3-4") != implement(expr_fingerprint, "4-3"), "Giữ thứ tự phép trừ."


def test_seed_reproducible_sha(implement, tmp_path):
    public = read_json("data/expected/public.json")
    rows = list(generate_rows(22, public["difficulty"]))
    for name, expected in public["split_sha256"].items():
        split = implement(build_splits, rows[::-1], HELDOUT_FAMILIES)[name]
        path = tmp_path / f"{name}.jsonl"
        write_jsonl(path, split)
        assert sha256(path) == expected, "Kiểm thứ tự ID và fingerprint cho seed 22."


def test_zero_std_prob_values(implement):
    assert implement(zero_std_prob, 0.5, 8) == 0.0078125, "Cộng xác suất toàn đúng và toàn sai."
    assert implement(zero_std_prob, 0.95, 8) == pytest.approx(0.6634204313281248), "Giữ đúng lũy thừa G."


def test_select_training_ids_bounds_and_order(implement):
    rows = [{"id": key, "family": key[0], "c": c}
            for key, c in (("a0", 0), ("a1", 5), ("a2", 4), ("b0", 8), ("b1", 1), ("b2", 4))]
    selected = implement(select_training_ids, rows, 4)
    assert selected == ["a2", "b2", "a1", "b1"], "Lọc c từ 1 đến 7 rồi ưu tiên nhóm gần c=4."
    assert implement(select_training_ids, rows, 3, per_family=False) == ["a2", "b2", "a1"], "Bỏ cân bằng khi per_family=False."
    assert implement(predict_zero_std, rows, ["a2", "b2"]) == 0.0078125, "Lấy trung bình xác suất theo ID."
    _, *pool = read_jsonl("data/base_passrate.jsonl")
    ids = implement(select_training_ids, pool)
    families = Counter(row["family"] for row in pool if row["id"] in ids)
    eligible = Counter(row["family"] for row in pool if 1 <= row["c"] <= 7)
    assert len(set(ids)) == 240 and all(
        count == eligible[family] or max(families.values()) - count <= 1
        for family, count in families.items()
    ), "Chọn đủ 240 ID và cân bằng theo họ còn ca đủ điều kiện."
