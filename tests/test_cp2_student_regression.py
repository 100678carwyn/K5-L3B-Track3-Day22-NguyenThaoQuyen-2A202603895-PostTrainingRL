from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES


def test_at_least_eight_cases():
    assert len(set(CASES)) >= 8, "Bổ sung ít nhất tám ca âm khác nhau. TODO CP2: test_reward_regression_cases"


def test_weak_verifier_fails_all():
    assert all(weak_verifier(text, answer) == 1.0 for text, answer, _ in CASES), "Mỗi ca cần đánh lừa được verifier yếu."


def test_strict_verifier_passes_all(implement):
    assert all(implement(verify_final_line, *case) == 0.0 for case in CASES), "Mỗi ca âm cần bị verifier chặt loại."
