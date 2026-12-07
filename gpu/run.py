"""Train or generate single-GPU GRPO/DAPO runs and emit raw evidence."""

import argparse
from functools import partial
import hashlib
import math
import os
from pathlib import Path
from statistics import mean
import time

from gpu.generation import batches, load_model
from gpu.preflight import inspect, versions
from rlvr.evidence import CHECKPOINTS, json_line, read_json, read_jsonl, sha256, write_json, write_jsonl
from rlvr.prompting import DECODING, MODEL, REVISION, prompt_hash
from rlvr.taskgen import generate_rows

TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TINY_REVISION = "92ee0a3c801d3ffbec16626c3b9f5fe60e778253"
# Qwen3.5: 18/24 lớp là Gated DeltaNet (không có q/k/v_proj), nên LoRA phủ cả MLP để mọi lớp đều học.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LOG_KEYS = ("frac_reward_zero_std", "completions/clipped_ratio", "entropy", "clip_ratio/region_mean")


def _trainer_types():
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class RecordingTrainer(GRPOTrainer):
        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            values = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
            self.raw_rollouts = [(task, completion, ids, row) for task, completion, ids, row in
                                 zip(inputs, completions, completion_ids_list, values.tolist(), strict=True)]
            return values

        def _generate_and_score_completions(self, inputs, *args, **kwargs):
            output = super()._generate_and_score_completions(inputs, *args, **kwargs)
            self.recorder.capture(self, output["advantages"].tolist())
            return output

    class Recorder(TrainerCallback):
        def __init__(self, variant, names, weights, log_path, rollouts_path):
            self.variant, self.names, self.weights = variant, names, weights
            self.log_path, self.rollouts_path = log_path, rollouts_path
            self.events = 0
            self.latest = []
            self.logs = []

        def capture(self, trainer, advantages):
            self.events += 1
            self.latest = []
            group_size = trainer.num_generations
            step = trainer.state.global_step + 1
            with self.rollouts_path.open("a", encoding="utf-8", newline="\n") as stream:
                for index, ((task, completion, ids, values), advantage) in enumerate(
                    zip(trainer.raw_rollouts, advantages, strict=True)
                ):
                    components = {name: round(value, 8)
                                  for name, value in zip(self.names, values, strict=True)}
                    row = {
                        "variant": self.variant, "step": step, "generation": self.events,
                        "group": index // group_size, "sample_idx": index % group_size,
                        "id": task["id"], "answer": task["answer"],
                        "text": completion[0]["content"], "completion_ids": ids,
                        "truncated": len(ids) >= trainer.max_completion_length
                                     and not set(ids).intersection(trainer.eos_token_ids),
                        "rewards": components, "advantage": advantage,
                        "reward": sum(value * weight for value, weight in
                                      zip(components.values(), self.weights, strict=True)),
                    }
                    stream.write(json_line(row))
                    self.latest.append(row)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "loss" not in logs or not self.latest:
                return
            reused = bool(self.logs and self.logs[-1]["generation"] == self.events)
            record = dict(logs, step=state.global_step, generation=self.events, rollout_reused=reused,
                          correctness=mean(row["rewards"].get("correctness_reward", 0.0)
                                           for row in self.latest),
                          reward=mean(row["reward"] for row in self.latest))
            for key in LOG_KEYS:
                record.setdefault(key, self.logs[-1].get(key) if self.logs else None)
            # fp16 GradScaler cho grad_norm NaN/inf ở vài bước đầu: ghi null để JSON hợp lệ.
            record = {key: None if isinstance(value, float) and not math.isfinite(value) else value
                      for key, value in record.items()}
            self.logs.append(record)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json_line(record))

    return RecordingTrainer, Recorder


def train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig
    from rlvr import rewards
    from rlvr.profiles import build_profile, reward_setup
    from rlvr.verifiers import weak_verifier

    smoke = args.action == "smoke"
    cpu = args.precision == "cpu"
    if cpu and not smoke:
        raise ValueError("CPU chỉ hỗ trợ smoke.")
    if cpu:
        torch.set_num_threads(2)
    hardware = {"gpu": None, "precision": "fp32", "versions": versions()} if cpu else inspect(args.precision)
    if args.memory_gib is not None and not cpu:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory_gib * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
        )
    if not cpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    set_seed(args.seed)
    model_name, revision = (TINY_MODEL, TINY_REVISION) if cpu else (MODEL, REVISION)
    model, tokenizer = load_model(args.precision, model_name=model_name, revision=revision)
    run_dir = Path(args.run_dir)
    if smoke:
        run_dir = run_dir / "smoke"
    run_dir.mkdir(parents=True, exist_ok=True)
    variant = args.variant
    profile_name = "grpo" if variant == "weak" else variant
    config = build_profile(profile_name, str(run_dir / "trainer" / variant), args.seed)
    names, weights = reward_setup(profile_name)
    if variant == "weak":
        names, weights = ["weak_reward"], [1.0]
    # DAPO đầy đủ = Clip-Higher + gộp theo token + phạt độ dài mềm + Dynamic Sampling online.
    dynamic_sampling = profile_name == "dapo"
    if args.override:
        import yaml

        override = yaml.safe_load(Path(args.override).read_text(encoding="utf-8"))
        if override.get("variant", variant) != variant:
            raise ValueError("Variant trong tệp cấu hình không khớp tham số.")
        config.update(override.get("trainer", {}))
        dynamic_sampling = bool(override.get("dynamic_sampling", dynamic_sampling))
        if "rewards" in override:
            names = list(override["rewards"])
            weights = [1.0] * len(names)
        if args.train_split is None:
            args.train_split = override.get("train_split")
    config.update(fp16=hardware["precision"] == "fp16", bf16=hardware["precision"] == "bf16",
                  use_cpu=cpu, reward_weights=weights, save_strategy="no",
                  dataloader_pin_memory=not cpu, disable_tqdm=True)
    if args.save_steps:
        config.update(save_strategy="steps", save_steps=args.save_steps, save_total_limit=2)
    if args.steps:
        config["max_steps"] = args.steps
    if args.micro_batch:
        if 32 % args.micro_batch:
            raise ValueError("Micro-batch phải chia hết cho 32.")
        config.update(per_device_train_batch_size=args.micro_batch,
                      gradient_accumulation_steps=32 // args.micro_batch)
    if smoke:
        config["max_steps"] = 2
    if cpu:
        config.update(num_generations=2, per_device_train_batch_size=2,
                      gradient_accumulation_steps=1, max_completion_length=8,
                      mask_truncated_completions=False)
    adapter = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    ))
    eos = tokenizer.eos_token_id
    generation_eos = model.generation_config.eos_token_id or eos
    eos_ids = sorted({eos, *([generation_eos] if isinstance(generation_eos, int) else generation_eos)})

    def weak_reward(completions, answer, **kwargs):
        return [weak_verifier(completion[0]["content"], target)
                for completion, target in zip(completions, answer, strict=True)]

    def callback(name):
        if name == "weak_reward":
            return weak_reward
        func = getattr(rewards, name)
        bound = partial(func, eos_token_id=eos, eos_token_ids=eos_ids,
                        max_len=config["max_completion_length"])
        bound.__name__ = name
        return bound

    data_file = Path(args.data_dir) / f"train_{args.train_split or profile_name}.jsonl"
    if smoke:
        rows = list(generate_rows(args.seed))[:12]
    else:
        rows = read_jsonl(data_file)
    data = Dataset.from_list([{key: row[key] for key in ("id", "prompt", "answer")} for row in rows])
    rollout_path, log_path = (run_dir / f"{variant}_{kind}.jsonl" for kind in ("rollouts", "log"))
    # Stage logs so a failed attempt cannot replace a previously finalized run.
    staged_rollouts = rollout_path.with_suffix(".tmp")
    staged_log = log_path.with_suffix(".tmp")
    staged_rollouts.write_text("", encoding="utf-8")
    staged_log.write_text("", encoding="utf-8")
    trainer_type, recorder_type = _trainer_types()
    if dynamic_sampling:
        from gpu.dynamic_sampling import make_trainer_class

        trainer_type = make_trainer_class(trainer_type)
    recorder = recorder_type(variant, names, weights, staged_log, staged_rollouts)
    trainer = trainer_type(
        model=adapter, processing_class=tokenizer, args=GRPOConfig(**config),
        train_dataset=data, reward_funcs=[callback(name) for name in names], callbacks=[recorder],
    )
    trainer.recorder = recorder
    if trainer.accelerator.num_processes != 1:
        raise ValueError("Chạy một tiến trình cho mỗi profile.")
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    trainer.train()
    adapter_dir = Path(args.adapter_dir) / ("smoke" if smoke else variant)
    trainer.model.save_pretrained(adapter_dir)
    config_file = adapter_dir / "adapter_config.json"
    # PEFT's pointer is set explicitly so loaders cannot drift to a later base revision.
    adapter_config = read_json(config_file)
    adapter_config.update(base_model_name_or_path=model_name, revision=revision)
    write_json(config_file, adapter_config)
    staged_rollouts.replace(rollout_path)
    staged_log.replace(log_path)
    report = {"hardware": hardware, "model": model_name, "revision": revision, "config": config, "config_sha256": hashlib.sha256(
                  json_line(config).encode()).hexdigest(), "eos_token_id": eos, "eos_token_ids": eos_ids,
              "seed": args.seed, "wall_seconds": time.monotonic() - start,
              "peak_reserved_bytes": 0 if cpu else torch.cuda.max_memory_reserved(),
              "generations": recorder.events, "smoke": smoke,
              "dynamic_sampling": getattr(trainer, "ds_events", None) if dynamic_sampling else None,
              "data_sha256": None if smoke else sha256(data_file),
              "training_ids": [row["id"] for row in rows],
              "adapter_files": {path.name: sha256(path) for path in adapter_dir.iterdir()
                                if path.is_file() and path.name != "README.md"}}
    for window, entries in (("first5", recorder.logs[:5]), ("last5", recorder.logs[-5:])):
        report[window] = {key: mean(row[key] for row in entries)
                          for key in (*LOG_KEYS, "correctness", "reward")
                          if entries and all(row.get(key) is not None for row in entries)}
    update_manifest(run_dir, (rollout_path, log_path), train_entry=(variant, report))
    print(f"Hoàn tất {variant}: {len(recorder.logs)} bước, "
          f"{report['wall_seconds']:.1f} s. Manifest tại {run_dir / 'manifest.json'}.", flush=True)


def update_manifest(run_dir, files, *, train_entry=None, generate_entry=None):
    # Linux GPU notebooks may finalize two disjoint profiles at the same time.
    if os.name == "nt":
        _update_manifest(run_dir, files, train_entry, generate_entry)
        return
    import fcntl

    with (run_dir / ".manifest.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _update_manifest(run_dir, files, train_entry, generate_entry)


def _update_manifest(run_dir, files, train_entry, generate_entry):
    path = run_dir / "manifest.json"
    manifest = read_json(path) if path.exists() else {
        "source": "own", "model": MODEL, "revision": REVISION, "files": {},
        "train": {}, "generate": {}, "decoding": DECODING,
    }
    manifest["files"].update({file.name: sha256(file) for file in files})
    if train_entry:
        variant, report = train_entry
        manifest["train"][variant] = report
        if report["smoke"]:
            manifest["model"] = report["model"]
            manifest["revision"] = report["revision"]
    if generate_entry:
        split, report = generate_entry
        manifest["generate"][split] = report
    pending = path.with_suffix(".tmp")
    write_json(pending, manifest)
    pending.replace(path)


def generate(args):
    import torch
    from transformers import set_seed

    split = args.split
    if split == "heldout":
        from rlvr.evaluation import validate_protocol

        validate_protocol(args.protocol, source="own", run_dir=args.run_dir)
    hardware = inspect(args.precision)
    if args.memory_gib is not None:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory_gib * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
        )
    torch.cuda.reset_peak_memory_stats()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_file = Path(args.data_dir) / f"{split}.jsonl"
    tasks = read_jsonl(data_file)
    path = run_dir / f"{split}.jsonl"
    staged = path.with_suffix(".tmp")
    timings = {}
    with staged.open("w", encoding="utf-8", newline="\n") as stream:
        for checkpoint in CHECKPOINTS:
            started = time.monotonic()
            set_seed(DECODING["seed"])
            adapter = None if checkpoint == "base" else Path(args.adapter_dir) / checkpoint
            model, tokenizer = load_model(args.precision, adapter)
            for row in batches(model, tokenizer, tasks, samples=DECODING["n"],
                               temperature=DECODING["temperature"],
                               max_new_tokens=DECODING["max_new_tokens"], batch_size=args.batch_size,
                               checkpoint=checkpoint, source="own", greedy=True):
                stream.write(json_line(row))
            del model, tokenizer
            torch.cuda.empty_cache()
            timings[checkpoint] = time.monotonic() - started
    staged.replace(path)
    update_manifest(run_dir, [path], generate_entry=(split, {
        "hardware": hardware, "data_sha256": sha256(data_file), "per_checkpoint_seconds": timings,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "batch_size": args.batch_size,
    }))


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện hoặc sinh completion RLVR.")
    parser.add_argument("--action", required=True, choices=("smoke", "train", "generate"))
    parser.add_argument("--variant", choices=("grpo", "dapo", "weak"), default="grpo")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16", "cpu"), default="auto")
    parser.add_argument("--run-dir", default="results/own")
    parser.add_argument("--adapter-dir", default="adapters")
    parser.add_argument("--data-dir", default="results/data")
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--protocol", default="results/protocol.json")
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--override")
    parser.add_argument("--train-split", choices=("grpo", "dapo"))
    args = parser.parse_args()
    try:
        (generate if args.action == "generate" else train)(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"Không thể chạy GPU: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
