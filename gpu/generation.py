"""Batched Hugging Face generation with shared formatting and decoding."""

import time

from labkit.device import cuda_precision
from rlvr.prompting import MODEL, REVISION, prompt_hash, render_prompt


def load_model(precision="auto", adapter=None, *, model_name=MODEL, revision=REVISION):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    selected = cuda_precision(torch, precision)
    device = "cpu" if selected == "fp32" else "cuda"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[selected]
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tokenizer


def batches(model, tokenizer, tasks, *, samples, temperature, max_new_tokens, batch_size,
            checkpoint, source, greedy=False):
    import torch

    eos = model.generation_config.eos_token_id
    eos_ids = ({eos} if isinstance(eos, int) else set(eos or ())) | {tokenizer.eos_token_id}
    modes = ((False,) if samples else ()) + ((True,) if greedy else ())
    if samples < 0 or not modes or batch_size < 1:
        raise ValueError("Cần ít nhất một mode sinh và batch dương.")
    start = time.monotonic()
    for offset in range(0, len(tasks), batch_size):
        chunk = tasks[offset:offset + batch_size]
        inputs = tokenizer([render_prompt(tokenizer, task["prompt"]) for task in chunk],
                           padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        width = inputs["input_ids"].shape[1]
        for is_greedy in modes:
            params = ({"temperature": 1.0, "top_p": 1.0, "top_k": 50} if is_greedy else
                      {"temperature": temperature, "top_p": 1.0, "top_k": 0})
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=not is_greedy, max_new_tokens=max_new_tokens,
                    num_return_sequences=1 if is_greedy else samples,
                    pad_token_id=tokenizer.pad_token_id, **params,
                )[:, width:].tolist()
            for index, ids in enumerate(output):
                task = chunk[index if is_greedy else index // samples]
                stop = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), None)
                truncated = stop is None and len(ids) == max_new_tokens
                ids = ids[:stop]
                yield {"id": task["id"], "family": task["family"], "answer": task["answer"],
                       "prompt_sha256": prompt_hash(task["prompt"]), "source": source,
                       "checkpoint": checkpoint, "sample_idx": samples if is_greedy else index % samples,
                       "greedy": is_greedy, "text": tokenizer.decode(ids, skip_special_tokens=True),
                       "length": len(ids), "truncated": truncated}
        if offset % max(batch_size, (64 // batch_size) * batch_size) == 0 or offset + batch_size >= len(tasks):
            print(f"Đã sinh {min(offset + batch_size, len(tasks))}/{len(tasks)} bài "
                  f"({time.monotonic() - start:.1f} s)", flush=True)
