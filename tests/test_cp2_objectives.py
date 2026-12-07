import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def test_adv_1001(implement):
    values, frac = implement(group_advantages, [1, 0, 0, 1], 4)
    expected = 0.5 / ((1 / 3) ** 0.5 + 1e-4)
    assert values == pytest.approx([expected, -expected, -expected, expected], abs=1e-6), "Dùng std mẫu với G−1."
    assert frac == 0.0, "Nhóm hỗn hợp có độ lệch chuẩn dương."


def test_adv_degenerate_zero(implement):
    assert implement(group_advantages, [0] * 4, 4) == ([0.0] * 4, 1.0), "Nhóm đồng điểm cho advantage bằng 0."


def test_clip_table_both_signs(implement):
    for ratio, advantage, expected in ((1.25, 1, -1.2), (0.75, -1, 0.8),
                                       (0.75, 1, -0.75), (1.25, -1, 1.25)):
        assert implement(clipped_token_loss, ratio, advantage) == pytest.approx(expected), "Chọn min trước khi đổi dấu."


def test_clip_higher(implement):
    assert implement(clipped_token_loss, 1.25, 1.0, 0.2, 0.28) == -1.25, "Clip-Higher nới cận trên."


def test_aggregate_grpo_vs_dapo_toy(implement):
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert implement(aggregate_loss, tokens, mask, "grpo") == 0.0, "GRPO lấy trung bình theo completion."
    assert implement(aggregate_loss, tokens, mask, "dapo") == 0.5, "DAPO lấy trung bình theo token không bị mask."


def test_aggregate_mask_empty(implement):
    assert implement(aggregate_loss, [[3], []], [[0], []], "dapo") == 0.0, "Mask rỗng không được chia cho 0."
    assert implement(aggregate_loss, [[3], []], [[1], []], "grpo") == 1.5, "Completion rỗng góp loss bằng 0."
