import pytest

from rlvr.evidence import read_json
from rlvr.verifiers import parse_final_line, verify_final_line, verify_integer

CASES = read_json("tests/fixtures/cp2/cases.json")


@pytest.mark.parametrize("text,answer,expected", CASES["integer"])
def test_verify_integer_deck_cases(implement, text, answer, expected):
    assert implement(verify_integer, text, answer) == expected, "Đối chiếu toàn chuỗi với số nguyên chuẩn."


def test_final_line_positive(implement):
    for text, answer, truncated, expected in CASES["strict"][:2]:
        assert implement(verify_final_line, text, answer, truncated) == expected, "Lấy dòng cuối khác rỗng."
        assert implement(parse_final_line, text) == int(answer), "Trả số nguyên từ tiền tố và giá trị hợp lệ."


def test_final_line_negative_format(implement):
    for text, answer, truncated, expected in CASES["strict"][2:]:
        assert implement(verify_final_line, text, answer, truncated) == expected, "Kiểm giá trị và hợp đồng C1."


def test_truncated_scores_zero(implement):
    assert implement(verify_final_line, "Đáp số: 12", "12", True) == 0.0, "Chuỗi bị cắt luôn nhận correctness bằng 0."
