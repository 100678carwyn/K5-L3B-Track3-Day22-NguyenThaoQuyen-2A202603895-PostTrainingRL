"""Serialization, hashes and coverage validation for replay evidence."""

import hashlib
import json
from pathlib import Path

CHECKPOINTS = ("base", "grpo", "dapo")
SOURCES = ("recorded", "own", "mock")


def json_line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_line(value).encode("utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json_line(row))


def source_dir(source, run_dir="results/own"):
    if source == "own":
        return Path(run_dir)
    if source == "recorded":
        return Path("data/recorded")
    if source == "mock":
        return Path("tests/fixtures/mock")
    raise ValueError("Nguồn phải là recorded, own hoặc mock.")


def verify_files(directory, files):
    directory = Path(directory).resolve()
    for name, expected in files.items():
        path = directory / name
        if (Path(name).is_absolute() or not path.resolve().is_relative_to(directory) or path.is_symlink()
                or not path.is_file() or sha256(path) != expected):
            raise ValueError(f"Tệp thiếu hoặc sai SHA-256: {path}")


def load_manifest(source, run_dir="results/own"):
    directory = source_dir(source, run_dir)
    if source == "recorded" and not (directory / "manifest.json").is_file():
        raise ValueError("Chưa có bản ghi recorded tại data/recorded/. Dùng --source own với run Colab hoặc Kaggle.")
    manifest = read_json(directory / "manifest.json")
    if manifest.get("source") != source:
        raise ValueError("Nhãn nguồn của manifest không khớp.")
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("Manifest thiếu bảng SHA-256 các tệp nguồn.")
    verify_files(directory, manifest["files"])
    return manifest


def require_manifest_files(manifest, *names):
    for name in names:
        if name not in manifest["files"]:
            raise ValueError(f"Manifest nguồn thiếu SHA-256 của {name}.")


def validate_coverage(rows, tasks, source, n=4, checkpoints=CHECKPOINTS):
    from .prompting import prompt_hash

    if source not in SOURCES:
        raise ValueError("Nguồn đánh giá không hợp lệ.")
    expected = {
        task["id"]: (task["family"], task["answer"], prompt_hash(task["prompt"]))
        for task in tasks
    }
    if len(expected) != len(tasks):
        raise ValueError("ID bài toán bị trùng.")
    seen = set()
    for row in rows:
        task_id = row.get("id")
        key = (task_id, row.get("checkpoint"), row.get("sample_idx"))
        if key in seen:
            raise ValueError(f"Mẫu bị trùng: {key}")
        if row.get("source") != source:
            raise ValueError(f"Thiếu hoặc sai nhãn nguồn: {task_id}")
        if (task_id not in expected or key[1] not in checkpoints or
                type(key[2]) is not int or not 0 <= key[2] <= n):
            raise ValueError(f"Mẫu ngoài phạm vi: {key}")
        if tuple(row.get(field) for field in ("family", "answer", "prompt_sha256")) != expected[task_id]:
            raise ValueError(f"Bài toán hoặc prompt sai: {task_id}")
        if (type(row.get("truncated")) is not bool or not isinstance(row.get("text"), str)
                or type(row.get("length")) is not int or not 0 <= row["length"] <= 128
                or row.get("greedy") is not (key[2] == n)):
            raise ValueError(f"Schema mẫu không hợp lệ: {key}")
        seen.add(key)
    for task_id in expected:
        for checkpoint in checkpoints:
            for sample in range(n + 1):
                if (task_id, checkpoint, sample) not in seen:
                    raise ValueError(f"Thiếu mẫu: {(task_id, checkpoint, sample)}")
