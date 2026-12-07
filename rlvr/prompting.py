"""Shared chat messages and decoding for training and evaluation."""

import hashlib
import json

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SYSTEM = (
    "Giải bài toán bằng số học nguyên. Viết phép tính ngắn ở các dòng đầu. "
    "Ở dòng cuối, ghi nhãn Đáp số, dấu hai chấm, một dấu cách rồi đến số nguyên. "
    "Dừng ngay sau số nguyên, bỏ đơn vị và dấu chấm."
)
EXAMPLES = (
    ("user", "Có 39 sản phẩm, xuất 10 sản phẩm. Tính số sản phẩm còn lại."),
    ("assistant", "39 - 10 = 29\nĐáp số: 29"),
    ("user", "Tính số lượng ròng khi nhập 48 và xuất 72 sản phẩm."),
    ("assistant", "48 - 72 = -24\nĐáp số: -24"),
)
CHAT_KWARGS = {"enable_thinking": False}
DECODING = {"n": 4, "temperature": 0.8, "top_p": 1.0, "top_k": 0,
            "max_new_tokens": 128, "seed": 2222, "greedy": True}


def build_prompt(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            *({"role": role, "content": content} for role, content in EXAMPLES),
            {"role": "user", "content": question}]


def render_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, **CHAT_KWARGS
    )


def prompt_hash(prompt: list[dict]) -> str:
    canonical = json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
