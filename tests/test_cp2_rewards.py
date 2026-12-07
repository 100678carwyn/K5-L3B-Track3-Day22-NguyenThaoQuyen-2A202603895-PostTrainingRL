import importlib.util

import pytest

from rlvr.rewards import correctness_reward, format_reward, overlong_penalty
from rlvr.verifiers import is_truncated


def test_callback_signature_and_order(implement):
    completions = [[{"role": "assistant", "content": text}] for text in ("Đáp số: 12", "Đáp số: 13", "Đáp số: 12")]
    result = implement(correctness_reward, completions, ["12"] * 3, [[0, 1], [0, 1], [0, 0]],
                       max_len=2, eos_token_id=1, extra=True)
    assert result == [1.0, 0.0, 0.0] and all(type(value) is float for value in result), "Giữ thứ tự và xử lý EOS."
    assert implement(is_truncated, [0, 0], 1, 2) is True, "Chạm giới hạn và thiếu EOS là bị cắt."
    with pytest.raises(ValueError):
        implement(correctness_reward, completions, ["12"], [[1]])


def test_conversational_completions(implement):
    completions = [[{"content": text}] for text in ("Đáp số: -12", "Mã phiếu: 12", "Đáp số: 3")]
    assert implement(format_reward, completions, answer=["12"] * 3) == [0.1, 0.0, 0.1], "Đọc content và tách định dạng khỏi đáp án."


def test_overlong_values(implement):
    ids = [[1] * i for i in (112, 120, 128, 129)]
    assert implement(overlong_penalty, ids) == [0.0, -0.5, -1.0, -1.0], "Tính phạt mềm tại bốn mốc độ dài."


@pytest.mark.skipif(importlib.util.find_spec("trl") is None, reason="Môi trường core không cài TRL.")
@pytest.mark.gpu
def test_overlong_matches_trl(implement):
    from trl.rewards import get_soft_overlong_punishment

    ids = [[1] * i for i in range(132)]
    helper = get_soft_overlong_punishment(max_completion_len=128, soft_punish_cache=16)
    assert implement(overlong_penalty, ids) == helper(ids), "Đối chiếu toàn miền độ dài với TRL."
