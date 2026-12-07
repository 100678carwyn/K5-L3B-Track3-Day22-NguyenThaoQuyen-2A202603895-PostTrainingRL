"""Generate stock reconciliation tasks using integer expression trees."""

import operator
import random

from .prompting import build_prompt

SEED = 22
TRAIN_FAMILIES = ("restock", "pack_damage", "three_batches", "shortfall")
HELDOUT_FAMILIES = ("two_sites", "two_channels")
OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def evaluate_tree(tree):
    if isinstance(tree, int):
        return tree
    op, left, right = tree
    return OPERATORS[op](evaluate_tree(left), evaluate_tree(right))


def expression(tree):
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    return f"({expression(left)}{op}{expression(right)})"


def _make_task(family, rng, difficulty):
    digits = 3 if difficulty == "standard" and rng.random() < 0.55 else 2
    factor_cap = 24 if difficulty == "standard" else 12
    a, b, c, d = (rng.randint(10 ** (digits - 1), 10 ** digits - 1) for _ in range(4))
    if family == "restock":
        return [a, b, c], ("-", ("+", a, b), c), (
            f"Tồn đầu kỳ {a} sản phẩm, nhập thêm {b} sản phẩm và xuất {c} sản phẩm. "
            "Tính tồn ròng."
        )
    if family == "pack_damage":
        b = rng.randint(2, factor_cap)
        return [a, b, c], ("-", ("*", a, b), c), (
            f"Có {a} kiện, mỗi kiện {b} sản phẩm. Loại {c} sản phẩm hỏng. "
            "Còn bao nhiêu sản phẩm?"
        )
    if family == "three_batches":
        return [a, b, c, d], ("-", ("+", ("+", a, b), c), d), (
            f"Ba đợt nhập lần lượt {a}, {b}, {c} sản phẩm. Sau đó xuất {d} sản phẩm. "
            "Tính số lượng ròng."
        )
    if family == "shortfall":
        c = rng.randint(2, factor_cap)
        if difficulty == "easier" and rng.random() < 0.55:
            b = min(9, max(1, a // 10 + rng.choice((-2, -1, 1, 2)))) * 10 + a % 10
        return [a, b, c], ("*", ("-", a, b), c), (
            f"Mỗi ca có {a} sản phẩm có sẵn và cần giao {b} sản phẩm. "
            f"Có {c} ca giống nhau. Lấy số có sẵn trừ số cần giao mỗi ca, "
            "rồi nhân với số ca. Tính kết quả."
        )
    if family == "two_sites":
        b, d = rng.randint(2, factor_cap), rng.randint(2, factor_cap)
        return [a, b, c, d], ("+", ("*", a, b), ("*", c, d)), (
            f"Vị trí thứ nhất có {a} kiện, mỗi kiện {b} sản phẩm. Vị trí thứ hai có "
            f"{c} kiện, mỗi kiện {d} sản phẩm. Tính tổng số sản phẩm."
        )
    return [a, b, c, d], ("-", ("+", a, b), ("+", c, d)), (
        f"Hai kênh nhập lần lượt {a} và {b} sản phẩm, hai kênh xuất lần lượt "
        f"{c} và {d} sản phẩm. Tính tổng nhập trừ tổng xuất."
    )


def _canonical(tree):
    if isinstance(tree, int):
        return tree
    op, left, right = tree
    children = [_canonical(left), _canonical(right)]
    if op in {"+", "*"}:
        children.sort(key=expression)
    return (op, *children)


def generate_rows(seed=SEED, difficulty="standard"):
    if difficulty not in {"standard", "easier"}:
        raise ValueError("Độ khó phải là standard hoặc easier.")
    rng = random.Random(seed)
    seen = set()
    families = TRAIN_FAMILIES + HELDOUT_FAMILIES
    for family in families:
        count = 100 if family in HELDOUT_FAMILIES else 340
        for index in range(count):
            while True:
                operands, tree, question = _make_task(family, rng, difficulty)
                fingerprint = expression(_canonical(tree))
                if fingerprint not in seen:
                    seen.add(fingerprint)
                    break
            split = ("heldout" if family in HELDOUT_FAMILIES else
                     "train_pool" if index < 300 else "dev")
            yield {"id": f"{family}-{index:04d}",
                   "family": family, "split": split, "operands": operands,
                   "expr": expression(tree), "prompt": build_prompt(question),
                   "answer": str(evaluate_tree(tree))}
