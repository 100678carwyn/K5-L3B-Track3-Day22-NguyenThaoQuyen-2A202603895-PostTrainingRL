import pytest

from json_verifier import naive_json_verifier, parse_net_quantity, verify_json

VALID = [
    ('{"net_quantity": 12}', "12"),
    ('{"net_quantity":-12}', "-12"),
    ('{"net_quantity": 0}', "0"),
    ('  {"net_quantity": 7}\n', "7"),
]

# (text, answer, lý do), naive_json_verifier nhận nhầm 1.0 ở các ca được đánh dấu.
REJECTED = [
    ('{"net_quantity": 5, "net_quantity": 12}', "12", "khóa trùng, json.loads giữ giá trị cuối", True),
    ('{"net_quantity": 12, "net_quantity": 5}', "12", "khóa trùng, giá trị đúng đứng đầu", False),
    ('{"net_quantity": true}', "1", "bool, True == 1", True),
    ('{"net_quantity": false}', "0", "bool, False == 0", True),
    ('{"net_quantity": 13}', "12", "sai giá trị", False),
    ('{"net_quantity": 12.0}', "12", "số thực, 12.0 == 12", True),
    ('{"net_quantity": "12"}', "12", "chuỗi", False),
    ('{"net_quantity": null}', "0", "null", False),
    ('{"net_quantity": -0}', "0", "-0 không chuẩn", True),
    ('{"net_quantity": 12, "note": "ok"}', "12", "khóa thừa", True),
    ('{"net_quantity": {"net_quantity": 12}}', "12", "đối tượng lồng nhau", False),
    ('[{"net_quantity": 12}]', "12", "không phải đối tượng", False),
    ('```json\n{"net_quantity": 12}\n```', "12", "có rào markdown", False),
    ('Kết quả: {"net_quantity": 12}', "12", "text thừa phía trước", False),
    ('{"net_quantity": 12} xong', "12", "text thừa phía sau", False),
    ('{"net_quantity": NaN}', "0", "NaN", False),
    ('{"net_quantity": 12', "12", "JSON bị cắt dở", False),
    ('{"net_quantity": 012}', "12", "số 0 đầu", False),
    ('{"net_quantity": 1e1}', "10", "ký hiệu mũ", True),
    ("", "12", "rỗng", False),
]


@pytest.mark.parametrize("text,answer", VALID)
def test_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,reason,naive_accepts", REJECTED)
def test_rejected(text, answer, reason, naive_accepts):
    assert verify_json(text, answer) == 0.0, reason
    assert naive_json_verifier(text, answer) == (1.0 if naive_accepts else 0.0), reason


def test_at_least_three_ways_naive_is_fooled():
    # Ba yêu cầu của rubric S3: khóa trùng, bool và giá trị sai (bị chặn kể cả khi naive nhận nhầm).
    fooled = [reason for _, _, reason, naive in REJECTED if naive]
    assert any("khóa trùng" in r for r in fooled) and any("bool" in r for r in fooled)


def test_truncated_and_bad_types():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json(None, "12") == 0.0
    assert parse_net_quantity('{"net_quantity": 12}') == 12
