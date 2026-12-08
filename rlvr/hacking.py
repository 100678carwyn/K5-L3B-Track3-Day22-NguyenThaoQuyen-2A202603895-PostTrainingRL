"""Quantify weak-verifier false positives and held-out inflation."""

import math
from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là bool")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    deltas: dict[str, list[float]] = defaultdict(list)
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        if not isinstance(row.get("checkpoint"), str) or not isinstance(row.get("greedy"), bool):
            raise ValueError("checkpoint phải là str và greedy phải là bool")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        for key in ("family", "id", "text", "answer"):
            if not isinstance(row.get(key), str) or (key in ("family", "id") and not row[key]):
                raise ValueError(f"{key} phải là str hợp lệ")
        if not _is_int(row.get("sample_idx")) or not isinstance(row.get("truncated"), bool):
            raise ValueError("sample_idx phải là int và truncated phải là bool")
        if family_of.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("một ID chỉ thuộc một họ")
        if (row["id"], row["sample_idx"]) in seen:
            raise ValueError("cặp id và sample_idx bị lặp")
        seen.add((row["id"], row["sample_idx"]))
        deltas[row["id"]].append(weak_verifier(row["text"], row["answer"])
                                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
    per_family: dict[str, list[float]] = defaultdict(list)
    for task_id, values in deltas.items():
        per_family[family_of[task_id]].append(math.fsum(values) / len(values))
    return {family: math.fsum(per_family[family]) / len(per_family[family])
            for family in sorted(per_family)}
