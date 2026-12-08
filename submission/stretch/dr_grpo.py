"""S4: biến thể objective Dr. GRPO, so với GRPO và DAPO của lab.

Dr. GRPO bỏ hai chỗ chuẩn hóa của GRPO mà bài báo cho là gây lệch:
  1. Chuẩn hóa độ dài: GRPO chia loss của mỗi completion cho độ dài của chính nó, nên token của
     completion dài có trọng số nhỏ hơn. Dr. GRPO chia cho hằng số `max_len` (cùng mẫu số
     cho mọi token).
  2. Chuẩn hóa theo std của nhóm: advantage chỉ là r_i - mean(r), không chia std.

Ví dụ tính tay nằm trong test_dr_grpo.py và phần docstring dưới đây.

  Advantage, rewards [1, 0, 0, 1], G = 4, mean = 0.5:
    GRPO     (r - mean) / (std + eps) = ±0.5 / (0.57735 + 1e-4) = ±0.86588
    Dr. GRPO  r - mean                 = ±0.5

  Gộp loss, hai completion có token loss [-1] (dài 1) và [1, 1, 1] (dài 3), mask toàn 1, max_len = 4:
    GRPO     trung bình từng completion rồi trung bình đều = (-1 + 1) / 2        = 0.0
    DAPO     tổng / tổng số token                           = 2 / 4              = 0.5
    Dr. GRPO tổng / (số completion * max_len)               = 2 / (2 * 4)        = 0.25
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards, G):
    """Advantage của Dr. GRPO: chỉ trừ trung bình nhóm, không chia std. Dùng lại scale='none'."""
    return group_advantages(rewards, G, scale="none")[0]


def aggregate_dr_grpo(per_token, mask, max_len):
    """Loss gộp: tổng token loss được giữ chia (số completion * max_len)."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("mỗi hàng phải là list cùng độ dài")
        if len(losses) > max_len:
            raise ValueError("completion dài hơn max_len")
        for loss, flag in zip(losses, flags):
            if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
                raise ValueError("token loss phải là số hữu hạn")
            if isinstance(flag, bool) or flag not in (0, 1):
                raise ValueError("mask phải là int 0 hoặc 1")
            total += loss * flag
    return total / (len(per_token) * max_len)
