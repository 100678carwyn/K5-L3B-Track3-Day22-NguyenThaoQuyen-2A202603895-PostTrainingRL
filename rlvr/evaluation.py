"""Lock evaluation criteria and score raw completion records."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import subprocess

import yaml

from .evidence import (CHECKPOINTS, load_manifest, read_json, read_jsonl, sha256,
                       require_manifest_files, source_dir, validate_coverage, write_json)
from .prompting import DECODING
from .taskgen import generate_rows

ACCEPTANCE_FIELDS = ("min_delta_pass_at_1", "min_ci_lower_pass_at_1", "min_delta_pass_at_4",
                     "min_format_rate", "max_family_drop_pass_at_1")
LOCKED_INPUTS = ("ACCEPTANCE.yaml", "rlvr/verifiers.py", "rlvr/prompting.py")
BOOTSTRAP = {"iters": 2000, "seed": 2209}


def acceptance():
    value = yaml.safe_load(Path("ACCEPTANCE.yaml").read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not all(
        type(value.get(key)) in (int, float) and math.isfinite(value[key])
        and (-1 <= value[key] <= 1 if index < 3 else 0 <= value[key] <= 1)
        for index, key in enumerate(ACCEPTANCE_FIELDS)
    ):
        raise ValueError("Điền đủ năm ngưỡng số hợp lệ trong ACCEPTANCE.yaml.")
    return {key: value[key] for key in ACCEPTANCE_FIELDS}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=False)


def require_committed(path, metrics_path=None):
    try:
        path = Path(path).resolve().relative_to(Path.cwd()).as_posix()
    except ValueError as error:
        raise ValueError("Protocol cần được lưu trong repo đang chạy.") from error
    head = git("show", f"HEAD:{path}")
    if head.returncode or hashlib.sha256(head.stdout).hexdigest() != sha256(path):
        raise ValueError("Cần commit protocol.json với thông điệp CP4: lock protocol.")
    lock_history = git("log", "--format=%H", "--diff-filter=AM", "HEAD", "--", path)
    locks = lock_history.stdout.decode().splitlines()
    if not locks:
        raise ValueError("Không tìm thấy commit khóa protocol.")
    if metrics_path and Path(metrics_path).resolve().is_relative_to(Path.cwd()):
        metrics = Path(metrics_path).resolve().relative_to(Path.cwd()).as_posix()
        history = git("log", "--format=%H", "--diff-filter=A", "HEAD", "--", metrics)
        created = history.stdout.decode().splitlines()
        if created and (locks[0] == created[-1] or
                        git("merge-base", "--is-ancestor", locks[0], created[-1]).returncode):
            raise ValueError("Commit protocol.json phải có trước commit tạo metrics.json.")
    return locks[0]


def tasks_for(split, source, run_dir):
    if source == "mock":
        return read_jsonl(source_dir(source) / f"{split}_tasks.jsonl")
    calibration = read_jsonl("data/base_passrate.jsonl")[0]["provenance"]
    tasks = [row for row in generate_rows(calibration["seed"], calibration["difficulty"])
             if row["split"] == split]
    # The reference split ordering is public and independent of student functions.
    return sorted(tasks, key=lambda row: row["id"])


def heldout_hash(source):
    if source == "mock":
        return sha256("tests/fixtures/mock/heldout_tasks.jsonl")
    from .evidence import json_line

    calibration = read_jsonl("data/base_passrate.jsonl")[0]["provenance"]
    tasks = sorted((task for task in generate_rows(calibration["seed"], calibration["difficulty"])
                    if task["split"] == "heldout"), key=lambda task: task["id"])
    return hashlib.sha256("".join(map(json_line, tasks)).encode()).hexdigest()


def lock_protocol(output, *, source="own", run_dir="results/own"):
    manifest = load_manifest(source, run_dir)
    require_manifest_files(manifest, "dev.jsonl")
    dev = read_json("results/dev.json")
    if dev.get("source") != source or dev.get("split") != "dev" or (
        dev.get("raw_sha256") != manifest["files"].get("dev.jsonl")
    ):
        raise ValueError("Chạy lại đánh giá dev với cùng nguồn trước khi khóa protocol.")
    if Path("results/metrics.json").exists() or (source == "own" and (Path(run_dir) / "heldout.jsonl").exists()):
        raise ValueError("Cần khóa protocol trước khi đánh giá held-out.")
    settings = acceptance()
    value = {"source": source, "input_sha256": {name: sha256(name) for name in LOCKED_INPUTS},
             "decoding": DECODING, "bootstrap": BOOTSTRAP, "acceptance": settings,
             "heldout_sha256": heldout_hash(source), "dev_sha256": sha256("results/dev.json"),
             "recorded_heldout_raw_sha256": manifest["files"].get("heldout.jsonl") if source == "recorded" else None,
             "locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")}
    write_json(output, value)
    return value


def validate_protocol(path, *, source, run_dir="results/own", metrics_path=None):
    manifest = load_manifest(source, run_dir)
    require_manifest_files(manifest, "dev.jsonl")
    protocol = read_json(path)
    if (protocol.get("source") != source or protocol.get("decoding") != DECODING
            or protocol.get("bootstrap") != BOOTSTRAP or protocol.get("acceptance") != acceptance()):
        raise ValueError("Nguồn, decoding hoặc ngưỡng không khớp protocol.")
    if protocol.get("input_sha256") != {name: sha256(name) for name in LOCKED_INPUTS}:
        raise ValueError("Tệp đã đổi sau khi khóa protocol.")
    if protocol.get("heldout_sha256") != heldout_hash(source):
        raise ValueError("SHA-256 tập held-out không khớp protocol.")
    if protocol.get("dev_sha256") != sha256("results/dev.json"):
        raise ValueError("Kết quả dev không khớp protocol.")
    dev = read_json("results/dev.json")
    if (dev.get("source") != source or dev.get("split") != "dev"
            or dev.get("raw_sha256") != manifest["files"]["dev.jsonl"]):
        raise ValueError("Completion dev khác nguồn đã khóa trong protocol.")
    if source == "recorded":
        require_manifest_files(manifest, "heldout.jsonl")
        if protocol.get("recorded_heldout_raw_sha256") != manifest["files"]["heldout.jsonl"]:
            raise ValueError("Completion held-out đã đổi sau khi khóa protocol.")
    if source != "mock":
        require_committed(path, metrics_path)
    return protocol


def decision_for(summaries, comparisons, settings):
    eligible = []
    base = summaries["base"]
    for checkpoint in ("grpo", "dapo"):
        comparison = comparisons[f"{checkpoint}_minus_base"]
        model = summaries[checkpoint]
        if (
            comparison["pass_at_1"]["delta"] >= settings["min_delta_pass_at_1"]
            and comparison["pass_at_1"]["lo"] > settings["min_ci_lower_pass_at_1"]
            and comparison["pass_at_4"]["delta"] >= settings["min_delta_pass_at_4"]
            and model["format_rate"] >= settings["min_format_rate"]
            and all(model["by_family"][family]["pass_at_1"] - reference["pass_at_1"]
                    >= -settings["max_family_drop_pass_at_1"] - 1e-12
                    for family, reference in base["by_family"].items())
        ):
            eligible.append((comparison["pass_at_1"]["delta"], checkpoint))
    if not eligible:
        return "KEEP_BASE"
    return f"ACCEPT_{max(eligible, key=lambda item: item[0])[1].upper()}"


def compute_metrics(rows, scorer, final_line, pass_at_k, paired_bootstrap, summarize):
    scored = []
    for row in rows:
        correct = int(scorer(row["text"], row["answer"], row["truncated"]))
        formatted = final_line(row["text"]) is not None
        scored.append(row | {"correct": correct, "formatted": formatted})
    summaries = summarize(scored)
    counts = defaultdict(int)
    families = {}
    for row in scored:
        if not row["greedy"]:
            counts[row["checkpoint"], row["id"]] += row["correct"]
            families[row["id"]] = row["family"]
    estimates = {
        k: {checkpoint: {task_id: pass_at_k(4, counts[checkpoint, task_id], k)
                         for task_id in families} for checkpoint in CHECKPOINTS}
        for k in (1, 4)
    }
    comparisons = {}
    for a, b in (("grpo", "base"), ("dapo", "base"), ("dapo", "grpo")):
        comparisons[f"{a}_minus_{b}"] = {
            f"pass_at_{k}": dict(zip(("delta", "lo", "hi"), paired_bootstrap(
                estimates[k][a], estimates[k][b], families, **BOOTSTRAP), strict=True))
            for k in (1, 4)
        }
    failures = {}
    for row in scored:
        if not row["correct"] and row["family"] not in failures:
            failures[row["family"]] = {key: row[key] for key in
                                      ("id", "checkpoint", "sample_idx", "answer", "text", "truncated")}
    return summaries, comparisons, failures


def evaluate_split(source, split, output, *, run_dir="results/own", protocol="results/protocol.json"):
    from .metrics import paired_bootstrap, pass_at_k, summarize
    from .verifiers import parse_final_line, verify_final_line

    manifest = load_manifest(source, run_dir)
    require_manifest_files(manifest, f"{split}.jsonl")
    locked = (validate_protocol(protocol, source=source, run_dir=run_dir, metrics_path=output)
              if split == "heldout" else None)
    path = source_dir(source, run_dir) / f"{split}.jsonl"
    tasks = tasks_for(split, source, run_dir)
    rows = read_jsonl(path)
    validate_coverage(rows, tasks, source)
    summaries, comparisons, failures = compute_metrics(
        rows, verify_final_line, parse_final_line, pass_at_k, paired_bootstrap, summarize
    )
    result = {"source": source, "split": split, "decoding": DECODING, "bootstrap": BOOTSTRAP,
              "coverage": {"rows": len(rows), "prompts": len(tasks)}, "raw_sha256": sha256(path),
              "checkpoints": summaries, "comparisons": comparisons, "failures_by_family": failures}
    if locked:
        result.update(decision=decision_for(summaries, comparisons, locked["acceptance"]),
                      protocol_sha256=sha256(protocol))
    write_json(output, result)
    return result
