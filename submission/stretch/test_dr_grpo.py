import pytest

from dr_grpo import aggregate_dr_grpo, dr_grpo_advantages
from rlvr.objectives import aggregate_loss, group_advantages


def test_advantage_hand_example():
    # rewards [1, 0, 0, 1], mean 0.5: Dr. GRPO giữ nguyên ±0.5, GRPO chia thêm std + eps.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    grpo = group_advantages([1, 0, 0, 1], 4)[0]
    assert grpo == pytest.approx([0.865875430, -0.865875430, -0.865875430, 0.865875430])


def test_advantage_scale_invariance_differs():
    # Nhân reward với 10: GRPO chia std nên advantage không đổi, Dr. GRPO tăng đúng 10 lần.
    small = dr_grpo_advantages([1, 0, 0, 1], 4)
    big = dr_grpo_advantages([10, 0, 0, 10], 4)
    assert big == pytest.approx([10 * value for value in small])
    assert group_advantages([10, 0, 0, 10], 4)[0] == pytest.approx(group_advantages([1, 0, 0, 1], 4)[0], abs=1e-3)


def test_aggregate_hand_example_three_objectives():
    per_token, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert aggregate_dr_grpo(per_token, mask, max_len=4) == 0.25  # 2 / (2 * 4)


def test_per_token_weight_does_not_depend_on_length():
    # Cùng một token loss x: với Dr. GRPO mỗi token luôn đóng góp x / (N * max_len),
    # nên tổng chỉ phụ thuộc số token, không phụ thuộc phân bố độ dài. GRPO thì khác.
    short_long = [[2.0], [2.0, 2.0, 2.0]]
    balanced = [[2.0, 2.0], [2.0, 2.0]]
    masks = lambda rows: [[1] * len(row) for row in rows]
    assert aggregate_dr_grpo(short_long, masks(short_long), 4) == aggregate_dr_grpo(balanced, masks(balanced), 4) == 1.0
    assert aggregate_loss(short_long, masks(short_long), "grpo") == aggregate_loss(balanced, masks(balanced), "grpo") == 2.0


def test_relation_with_dapo():
    per_token, mask = [[-1.0, 3.0], [2.0, 1.0, 1.0], [0.5]], [[1, 1], [1, 1, 0], [1]]
    kept = sum(sum(f for f in row) for row in mask)
    assert aggregate_dr_grpo(per_token, mask, 8) == pytest.approx(
        aggregate_loss(per_token, mask, "dapo") * kept / (len(per_token) * 8))


def test_mask_and_domain():
    assert aggregate_dr_grpo([[5.0, 5.0]], [[0, 0]], 4) == 0.0
    assert aggregate_dr_grpo([], [], 4) == 0.0
    for args in (([[1.0]], [[1]], 0), ([[1.0]], [[2]], 4), ([[1.0, 1.0]], [[1]], 4), ([[1.0] * 5], [[1] * 5], 4)):
        with pytest.raises(ValueError):
            aggregate_dr_grpo(*args)
