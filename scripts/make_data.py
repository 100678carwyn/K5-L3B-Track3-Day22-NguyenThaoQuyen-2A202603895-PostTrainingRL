"""Build core split files and offline calibration artifacts."""

from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import platform
import random

from rlvr.data import build_splits, predict_zero_std, select_training_ids
from rlvr.evidence import read_jsonl, sha256, write_json, write_jsonl
from rlvr.prompting import prompt_hash
from rlvr.taskgen import HELDOUT_FAMILIES, generate_rows


def measured_passrates(path, pool):
    provenance, *rates = read_jsonl(path)
    metadata = provenance.get("provenance", {})
    if metadata.get("samples") != 8:
        raise ValueError("Calibration cần tám mẫu mỗi bài.")
    if len(rates) != len(pool) or {row["id"] for row in rates} != {row["id"] for row in pool}:
        raise ValueError("Calibration thiếu hoặc trùng ID của train pool.")
    by_id = {row["id"]: row for row in rates}
    for row in pool:
        observed = by_id[row["id"]]
        if (observed["family"] != row["family"] or type(observed["c"]) is not int
                or not 0 <= observed["c"] <= 8 or observed["n"] != 8):
            raise ValueError(f"Số mẫu calibration sai: {row['id']}")
        if observed["prompt_sha256"] != prompt_hash(row["prompt"]):
            raise ValueError(f"Prompt calibration sai: {row['id']}")
    digest = hashlib.sha256("".join(row["prompt_sha256"] for row in rates).encode()).hexdigest()
    if digest != metadata.get("prompt_set_sha256"):
        raise ValueError("SHA-256 tập prompt calibration không khớp.")
    return metadata, rates


def installed_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def make_data(seed=22, output="results/data", passrate="data/base_passrate.jsonl"):
    output = Path(output)
    provenance = read_jsonl(passrate)[0]["provenance"]
    difficulty = provenance["difficulty"]
    splits = build_splits(list(generate_rows(provenance["seed"], difficulty)), HELDOUT_FAMILIES)
    pool = splits["train_pool"]
    provenance, rates = measured_passrates(passrate, pool)
    by_id = {row["id"]: row for row in pool}
    train_ids = {
        "train_grpo": random.Random(seed).sample(sorted(by_id), 240),
        "train_dapo": select_training_ids(rates),
    }
    parts = {key: [by_id[task_id] for task_id in ids] for key, ids in train_ids.items()}
    parts.update(dev=splits["dev"], heldout=splits["heldout"])
    files, counts = {}, {}
    for name, subset in parts.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, subset)
        files[path.name] = sha256(path)
        counts[name] = dict(Counter(row["family"] for row in subset))
    predictions = {key: predict_zero_std(rates, ids) for key, ids in train_ids.items()}
    calibration = {"ids": train_ids["train_dapo"], "seed": seed,
                   "predicted_zero_std": predictions, "G": 8,
                   "passrate_sha256": sha256(passrate),
                   "generator_seed": provenance["seed"]}
    write_json(output.parent / "calibration.json", calibration)
    manifest = {"seed": seed, "generator_seed": provenance["seed"], "difficulty": difficulty, "files": files, "counts": counts,
                "predicted_zero_std": predictions, "generator_sha256": sha256("rlvr/taskgen.py"),
                "versions": {"python": platform.python_version(), "pytest": installed_version("pytest"),
                             "PyYAML": installed_version("PyYAML")}}
    write_json(output / "manifest.json", manifest)
    return manifest
