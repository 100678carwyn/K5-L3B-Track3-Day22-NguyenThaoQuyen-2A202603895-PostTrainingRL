"""S3: verifier cho đầu ra JSON có trường `net_quantity`.

Hợp đồng: sau khi bỏ whitespace hai đầu, toàn bộ text phải là đúng một đối tượng JSON
`{"net_quantity": <số nguyên>}`. Từ chối:
  - khóa trùng (json.loads mặc định lấy giá trị cuối và âm thầm bỏ khóa đầu),
  - bool (trong Python True == 1, nên so sánh int thô sẽ nhận nhầm),
  - số thực, chuỗi, null, mảng, đối tượng lồng nhau, NaN và Infinity,
  - số nguyên không chuẩn (-0, hoặc có dấu cộng, số 0 đầu mà JSON đã cấm sẵn),
  - khóa thừa, text thừa quanh đối tượng, completion bị cắt.
"""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")
FIELD = "net_quantity"


class _Rejected(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Rejected("khóa trùng")
    return dict(pairs)


def _canonical_int(raw):
    # parse_int nhận nguyên văn chuỗi số, nên bắt được "-0" mà int() sẽ che đi.
    if not _CANONICAL.fullmatch(raw):
        raise _Rejected("số nguyên không chuẩn")
    return int(raw)


def _no_constant(name):
    raise _Rejected(f"hằng không hợp lệ: {name}")


def parse_net_quantity(text):
    """Trả int nếu text đúng hợp đồng, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_int=_canonical_int, parse_constant=_no_constant)
    except (ValueError, RecursionError):  # json.JSONDecodeError và _Rejected đều là ValueError
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    number = value[FIELD]
    if isinstance(number, bool) or not isinstance(number, int):
        return None
    return number


def verify_json(text, answer, truncated=False):
    """Trả 1.0 khi text đúng hợp đồng và net_quantity bằng answer, 0.0 trong mọi ca còn lại."""
    if not isinstance(answer, str) or not _CANONICAL.fullmatch(answer):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and str(value) == answer else 0.0


def naive_json_verifier(text, answer):
    """Verifier ngây thơ để đối chứng: json.loads rồi so `==` với int(answer)."""
    try:
        return float(json.loads(text)[FIELD] == int(answer))
    except (ValueError, KeyError, TypeError):
        return 0.0
