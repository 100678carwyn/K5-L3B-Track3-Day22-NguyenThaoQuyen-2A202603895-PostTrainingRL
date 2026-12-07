import ast
from pathlib import Path

from rlvr.evidence import read_json
from rlvr.prompting import CHAT_KWARGS, build_prompt, prompt_hash, render_prompt
from rlvr.taskgen import generate_rows


def test_prompt_hash_frozen():
    prompt = build_prompt("Tính 7 + 5.")
    assert prompt_hash(prompt) == read_json("data/expected/public.json")["prompt_sha256"], "Giữ nguyên prompt builder."


def test_train_eval_same_builder():
    class Tokenizer:
        def apply_chat_template(self, prompt, **kwargs):
            assert kwargs == dict(CHAT_KWARGS, tokenize=False, add_generation_prompt=True), "Sinh với cùng chat template."
            return prompt

    prompt = next(generate_rows())["prompt"]
    for filename, module, name in (("gpu/generation.py", "rlvr.prompting", "render_prompt"),
                                   ("gpu/run.py", "gpu.generation", "batches")):
        tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
        assert any(isinstance(node, ast.ImportFrom) and node.module == module
                   and name in {alias.name for alias in node.names} for node in tree.body)
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == name for node in ast.walk(tree))
    assert render_prompt(Tokenizer(), prompt) == prompt, "Giữ nguyên các message sinh bởi generator."
