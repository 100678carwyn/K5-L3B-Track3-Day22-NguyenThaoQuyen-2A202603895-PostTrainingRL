"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _is_finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("cần 1 <= k <= n và 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict")
    if not a or not (a.keys() == b.keys() == families.keys()):
        raise ValueError("ba dict phải cùng tập ID và không rỗng")
    if not all(_is_name(key) for key in a):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_finite(a[key]) and _is_finite(b[key]) for key in a):
        raise ValueError("a và b phải chứa số hữu hạn")
    if not all(_is_name(value) for value in families.values()):
        raise ValueError("tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải là int dương và seed là int")
    by_family: dict[str, list[float]] = defaultdict(list)
    for key in sorted(a):
        by_family[families[key]].append(a[key] - b[key])
    groups = [by_family[name] for name in sorted(by_family)]
    total = sum(len(group) for group in groups)
    point = math.fsum(value for group in groups for value in group) / total
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for group in groups:
            size = len(group)
            drawn.extend(group[rng.randrange(size)] for _ in range(size))
        means.append(math.fsum(drawn) / total)
    means.sort()
    # Chỉ số nearest-rank ceil(p * iters) - 1, dùng số nguyên để tránh sai số float.
    lo = means[-(-iters * 25 // 1000) - 1]
    hi = means[-(-iters * 975 // 1000) - 1]
    return point, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int")
    ks = list(k_list)
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải gồm int dương duy nhất")
    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        if not all(_is_name(row.get(key)) for key in ("checkpoint", "family", "id")):
            raise ValueError("checkpoint, family, id phải là str khác rỗng")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        if not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated")):
            raise ValueError("greedy, formatted, truncated phải là bool")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        pairs[row["checkpoint"], row["id"]].append(row)
    for group in pairs.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("mỗi cặp checkpoint, id chỉ có một họ")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError("sample_idx trùng trong cặp")
        if sum(row["greedy"] for row in group) != 1:
            raise ValueError("mỗi cặp cần đúng một mẫu greedy")
        normal = sum(not row["greedy"] for row in group)
        if normal < 1 or any(k > normal for k in ks):
            raise ValueError("thiếu mẫu thường hoặc k lớn hơn số mẫu thường")

    def block(group_rows):
        by_id: dict[str, list[dict]] = defaultdict(list)
        for row in group_rows:
            by_id[row["id"]].append(row)
        result = {}
        for k in ks:
            scores = []
            for items in by_id.values():
                normal = [row for row in items if not row["greedy"]]
                scores.append(pass_at_k(len(normal), sum(row["correct"] for row in normal), k))
            result[f"pass_at_{k}"] = math.fsum(scores) / len(scores)
        greedy = [row["correct"] for row in group_rows if row["greedy"]]
        count = len(group_rows)
        result["greedy_accuracy"] = math.fsum(greedy) / len(greedy)
        result["format_rate"] = math.fsum(row["formatted"] for row in group_rows) / count
        result["truncation_rate"] = math.fsum(row["truncated"] for row in group_rows) / count
        result["mean_length"] = math.fsum(row["length"] for row in group_rows) / count
        return result

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_checkpoint[row["checkpoint"]].append(row)
    summary = {}
    for name in sorted(by_checkpoint):
        group_rows = by_checkpoint[name]
        entry = block(group_rows)
        families: dict[str, list[dict]] = defaultdict(list)
        for row in group_rows:
            families[row["family"]].append(row)
        entry["by_family"] = {family: block(families[family]) for family in sorted(families)}
        summary[name] = entry
    return summary
