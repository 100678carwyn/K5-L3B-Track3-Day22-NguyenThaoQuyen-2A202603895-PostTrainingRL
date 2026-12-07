import pytest

from rlvr.dynamic_sampling import DynamicSampler, is_signal_group


def test_signal_group_examples(implement):
    assert implement(is_signal_group, [1.0, 0.0, 0.0, 1.0]) is True, "Nhóm hỗn hợp có tín hiệu."
    assert implement(is_signal_group, [1.0, 1.0, 1.0, 1.0]) is False, "Nhóm toàn đúng cho advantage 0."
    assert implement(is_signal_group, [0.1, 0.1 + 1e-9]) is False, "Chênh lệch dưới tol coi như đồng điểm."
    assert implement(is_signal_group, [-1.0, 0.1]) is True, "Reward âm (phạt độ dài) vẫn tạo tín hiệu."


@pytest.mark.parametrize("bad", ([1.0], [True, False], [1.0, float("nan")], "10"))
def test_signal_group_rejects(implement, bad):
    with pytest.raises(ValueError):
        implement(is_signal_group, bad)


def test_docstring_example(implement):
    sampler = implement(DynamicSampler, 2, 3)
    assert sampler.offer([[1, 1], [0, 1]]) == [1], "Vòng 1 chỉ giữ nhóm 1."
    assert not sampler.done() and sampler.missing() == 1, "Còn thiếu một nhóm."
    assert sampler.offer([[0, 0], [1, 0]]) == [3], "Chỉ số đánh tiếp qua vòng."
    plan = sampler.take()
    assert (plan["kept"], plan["filled"], plan["rounds"], plan["groups_generated"]) == ([1, 3], [], 2, 4)
    assert plan["signal_rate"] == 1.0


def test_fill_with_zero_std_after_max_rounds(implement):
    sampler = implement(DynamicSampler, 4, 2)
    sampler.offer([[1, 1, 1], [0, 1, 0], [0, 0, 0], [1, 1, 1]])
    sampler.offer([[0, 0, 0], [1, 0, 1]])
    assert sampler.done(), "Hết max_rounds thì dừng dù chưa đủ."
    plan = sampler.take()
    assert plan["kept"] == [1, 5] and plan["filled"] == [0, 2], "Bù bằng nhóm đồng điểm theo thứ tự đến."
    assert plan["signal_rate"] == 0.5


def test_keeps_at_most_need(implement):
    sampler = implement(DynamicSampler, 2, 3)
    assert sampler.offer([[0, 1], [1, 0], [0, 1]]) == [0, 1], "Không giữ quá need nhóm."
    assert sampler.done() and sampler.take()["kept"] == [0, 1]
    with pytest.raises(RuntimeError):
        sampler.offer([[0, 1]])


def test_take_before_done_and_bad_args(implement):
    sampler = implement(DynamicSampler, 3, 2)
    sampler.offer([[0, 1]])
    with pytest.raises(RuntimeError):
        sampler.take()
    for args in ((0, 2), (2, 0), (True, 2), (2.0, 2)):
        with pytest.raises(ValueError):
            DynamicSampler(*args)
