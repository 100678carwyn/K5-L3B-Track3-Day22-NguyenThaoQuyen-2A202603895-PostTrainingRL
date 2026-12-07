"""Validate your own run evidence and submission integrity."""

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .evidence import (json_line, load_manifest, read_json, read_jsonl, require_manifest_files,
                       sha256, validate_coverage, verify_files)
from .prompting import DECODING, MODEL, REVISION
from .taskgen import generate_rows

PINS = {"pytest": "8.4.2", "PyYAML": "6.0.3"}
EDITABLE = {f"rlvr/{name}.py" for name in
            ("data", "verifiers", "rewards", "objectives", "profiles", "dynamic_sampling",
             "metrics", "hacking")}
EDITABLE |= {"ACCEPTANCE.yaml", "student_tests/test_reward_regression.py"}
CPU_RESULTS = ("preflight.json", "data/train_grpo.jsonl", "data/train_dapo.jsonl", "data/dev.jsonl",
               "data/heldout.jsonl", "data/manifest.json", "calibration.json")
OWN_RESULTS = ("trace.json", "dev.json", "protocol.json", "metrics.json", "hacking.json")
SECRET_PATTERN = re.compile(r"sk-or-v1-[0-9a-f]{32,}|sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}")


def frozen_violations(root, baseline=None):
    root = Path(root)
    baseline = Path(baseline) if baseline else root / "FROZEN.sha256"
    try:
        entries = [line.split("  ", 1) for line in baseline.read_text(encoding="utf-8").splitlines()]
    except OSError:
        return ["Thiếu FROZEN.sha256."]
    if not entries:
        return ["FROZEN.sha256 không có mục kiểm tra."]
    manifest = root / "FROZEN.sha256"
    violations = []
    if not manifest.is_file() or sha256(manifest) != sha256(baseline):
        violations.append("FROZEN.sha256 bị thay đổi.")
    for entry in entries:
        if len(entry) != 2 or not re.fullmatch("[a-f0-9]{64}", entry[0]):
            violations.append("Dòng SHA-256 frozen không hợp lệ.")
            continue
        digest, name = entry
        path = root / name
        if (not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or
                not path.is_file() or sha256(path) != digest):
            violations.append(f"Tệp frozen thiếu hoặc bị thay đổi: {name}")
    return violations


def preflight():
    issues = []
    if shutil.which("git") is None:
        issues.append("Cài Git để kiểm commit khóa protocol.")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        issues.append("Dùng Python 3.11 đến 3.13, khuyến nghị Python 3.12.")
    versions = {}
    for package, pin in PINS.items():
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
        if versions[package] != pin:
            issues.append(f"Cài {package}=={pin} từ requirements.lock.")
    result_dir = Path("results")
    try:
        result_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=result_dir):
            pass
    except OSError:
        issues.append("Không ghi được vào results/.")
    try:
        verify_files(Path("."), read_json("data/expected/public.json")["fixture_sha256"])
    except (KeyError, ValueError, OSError) as error:
        issues.append(f"Dữ liệu công khai chưa hợp lệ: {error}")
    if os.environ.get("LLM_MODE", "mock") == "mock":
        dotenv = Path(".env")
        if dotenv.is_file() and re.search(r"(?m)^\s*(?:OPENROUTER_API_KEY|LLM_API_KEY)\s*=\s*[^\s#]", dotenv.read_text(encoding="utf-8")):
            issues.append("Xóa key khỏi .env khi chạy mock.")
    return {"ok": not issues, "issues": issues, "versions": versions, "python": sys.version.split()[0],
            "gpu": "chưa kiểm trên laptop, chạy python -m gpu.preflight trên Colab hoặc Kaggle", "source": "own"}


def _check_score(score):
    required = {"id", "rubric_row", "status", "points", "max_points", "measured",
                "expected", "reason", "evidence"}
    return (score.get("lab") == "t3d22" and score.get("mode") == "public"
            and score.get("version") == "1.0.0" and score.get("llm_mode") == "mock"
            and re.fullmatch("[a-f0-9]{40}", score.get("commit", "")) is not None
            and score.get("d_max") == 81 and isinstance(score.get("checks"), list)
            and all(required <= check.keys() and check["status"] in {"pass", "fail", "error", "skip"}
                    and check["points"] == (check["max_points"] if check["status"] == "pass" else 0)
                    for check in score["checks"])
            and sum(check["max_points"] for check in score["checks"]) == 81
            and sum(check["points"] for check in score["checks"]) == score.get("d_points")
            and not score.get("rule_violations"))


def submit_violations(*, cpu_only=False, check_score=True):
    from .evaluation import validate_protocol

    root = Path(".")
    issues = frozen_violations(root)
    for folder in ("submission", "results", "rlvr", "student_tests", "adapters"):
        for path in (root / folder).rglob("*"):
            if not path.is_file():
                continue
            if path.is_symlink():
                issues.append(f"Tệp nộp không được là liên kết: {path}")
                continue
            if path.suffix in {".json", ".jsonl", ".md", ".py", ".yaml", ".txt"}:
                if SECRET_PATTERN.search(path.read_text(encoding="utf-8")):
                    issues.append(f"Có dấu hiệu chứa key: {path}")
    if Path(".env").exists():
        issues.append("Bỏ tệp .env khỏi workspace nộp.")
    for name in ("REPORT.md", "REFLECTION.md"):
        path = Path("submission") / name
        if not path.is_file() or not path.read_text(encoding="utf-8").strip() or "_(điền)_" in path.read_text(encoding="utf-8"):
            issues.append(f"Hoàn thành {path}.")
    required = CPU_RESULTS + (() if cpu_only else OWN_RESULTS)
    if check_score:
        required += ("score_public.json",)
    for name in required:
        if not (Path("results") / name).is_file():
            issues.append(f"Thiếu results/{name}.")
    if issues:
        return issues
    try:
        if check_score and not _check_score(read_json("results/score_public.json")):
            issues.append("Chạy lại evaluate.py để ghi score_public.json đúng schema.")
        if read_json("results/preflight.json").get("ok") is not True:
            issues.append("Chạy lại preflight bằng môi trường core hợp lệ.")
        if not cpu_only:
            for name in ("trace.json", "dev.json", "metrics.json", "hacking.json"):
                if read_json(Path("results") / name).get("source") != "own":
                    issues.append(f"results/{name} cần nguồn own.")
            validate_protocol("results/protocol.json", source="own", metrics_path="results/metrics.json")
            check_run("results/own", require_eval=True)
        manifest = read_json("results/data/manifest.json")
        if (manifest.get("seed") != 22 or manifest.get("generator_seed") != 22
                or not manifest.get("versions") or not all(manifest["versions"].values())):
            issues.append("Manifest dữ liệu cần seed 22 và phiên bản công cụ.")
        verify_files("results/data", manifest["files"])
        require_manifest_files(manifest, "train_grpo.jsonl", "train_dapo.jsonl", "dev.jsonl", "heldout.jsonl")
        calibration = read_json("results/calibration.json")
        dapo_ids = [row["id"] for row in read_jsonl("results/data/train_dapo.jsonl")]
        if (len(set(dapo_ids)) != 240 or dapo_ids != calibration.get("ids")
                or calibration.get("passrate_sha256") != sha256("data/base_passrate.jsonl")):
            issues.append("Đối chiếu 240 ID DAPO và SHA-256 bảng calibration.")
    except (KeyError, TypeError, ValueError, OSError) as error:
        issues.append(f"Bằng chứng nộp chưa hợp lệ: {error}")
    return issues


def _round_sizes(event):
    sizes = event["round_groups"]
    if (len(sizes) != event["rounds"] or sum(sizes) != event["groups_generated"]
            or any(type(size) is not int or not 1 <= size <= 4 for size in sizes)):
        raise ValueError("Bản ghi Dynamic Sampling không khớp số vòng hoặc số nhóm.")
    return sizes


def check_run(run_dir, adapter_dir="adapters", *, require_eval=False):
    manifest = load_manifest("own", run_dir)
    if manifest.get("model") != MODEL or manifest.get("revision") != REVISION or manifest.get("decoding") != DECODING:
        raise ValueError("Model revision hoặc tham số sinh đã thay đổi.")
    rates = read_jsonl("data/base_passrate.jsonl")[0]["provenance"]
    tasks = list(generate_rows(rates["seed"], rates["difficulty"]))
    train_ids = {task["id"] for task in tasks if task["split"] == "train_pool"}
    for variant in ("grpo", "dapo"):
        require_manifest_files(manifest, f"{variant}_log.jsonl", f"{variant}_rollouts.jsonl")
        meta = manifest["train"][variant]
        ids = set(meta["training_ids"])
        if (meta["smoke"] or len(meta["training_ids"]) != 240 or len(ids) != 240
                or not ids <= train_ids):
            raise ValueError(f"Nguồn train hoặc danh sách ID không hợp lệ: {variant}")
        config = meta["config"]
        if hashlib.sha256(json_line(config).encode()).hexdigest() != meta["config_sha256"]:
            raise ValueError(f"Cấu hình không khớp SHA-256: {variant}")
        log = read_jsonl(Path(run_dir) / f"{variant}_log.jsonl")
        if len(log) < 10 or [row["step"] for row in log] != list(range(1, len(log) + 1)):
            raise ValueError(f"Cần ít nhất 10 bước log liên tiếp: {variant}")
        if any(not math.isfinite(row["reward"]) or not 0 <= row["correctness"] <= 1 for row in log):
            raise ValueError(f"Chỉ số log không hợp lệ: {variant}")
        rollouts = read_jsonl(Path(run_dir) / f"{variant}_rollouts.jsonl")
        group_size = config["num_generations"]
        keys = {(row["generation"], row["group"], row["sample_idx"]) for row in rollouts}
        # Dynamic Sampling sinh thêm vòng với ít nhóm hơn: mỗi vòng là một generation riêng.
        ds_events = meta.get("dynamic_sampling")
        groups = ([4] * meta["generations"] if ds_events is None else
                  [count for event in ds_events for count in _round_sizes(event)])
        expected_keys = {(event, group, sample) for event, count in enumerate(groups, 1)
                         for group in range(count) for sample in range(8)}
        if (group_size != 8 or len(groups) != meta["generations"] or len(keys) != len(rollouts)
                or keys != expected_keys or any(row["id"] not in ids for row in rollouts)):
            raise ValueError(f"Nhóm rollout không đầy đủ: {variant}")
        adapter = Path(adapter_dir) / variant
        if not {"adapter_config.json", "adapter_model.safetensors"} <= meta["adapter_files"].keys():
            raise ValueError(f"Thiếu tệp adapter LoRA: {variant}")
        verify_files(adapter, meta["adapter_files"])
        if sum((adapter / path).stat().st_size for path in meta["adapter_files"]) > 50_000_000:
            raise ValueError(f"Adapter vượt 50 MB: {variant}")
    for split in ("dev", "heldout"):
        if require_eval:
            require_manifest_files(manifest, f"{split}.jsonl")
        if f"{split}.jsonl" in manifest["files"]:
            subset = [task for task in tasks if task["split"] == split]
            validate_coverage(read_jsonl(Path(run_dir) / f"{split}.jsonl"), subset, "own")
    return {"status": "PASS", "source": "own", "run_dir": str(run_dir)}
