"""Tái tạo số liệu S1 và S2 trong REPORT mục 6 từ results/extra-weak, results/abl_online_sampling và results/own.

Chạy từ gốc repo: python3 submission/stretch/analyze_bonus.py
"""

import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr.metrics import pass_at_k  # noqa: E402
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier  # noqa: E402


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def c1(row):
    return verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0


def weak(row):
    return weak_verifier(row["text"], row["answer"]) == 1.0


def train_rates(rows):
    steps = sorted({row["step"] for row in rows})

    def block(part):
        n = len(part)
        return {"n": n, "weak": sum(map(weak, part)) / n, "c1": sum(map(c1, part)) / n,
                "inflation": (sum(map(weak, part)) - sum(map(c1, part))) / n,
                "format": sum(parse_final_line(r["text"]) is not None for r in part) / n}

    return {"first5": block([r for r in rows if r["step"] <= steps[4]]),
            "last5": block([r for r in rows if r["step"] >= steps[-5]]), "all": block(rows)}


def dev_rates(rows):
    normal = [row for row in rows if not row["greedy"]]
    by_id = collections.defaultdict(list)
    for row in normal:
        by_id[row["id"]].append(row)
    pass1 = lambda check: st.mean(pass_at_k(len(v), sum(map(check, v)), 1) for v in by_id.values())
    weak_p, c1_p = pass1(weak), pass1(c1)
    return {"weak_pass1": weak_p, "c1_pass1": c1_p, "inflation": weak_p - c1_p,
            "format": st.mean(parse_final_line(r["text"]) is not None for r in normal),
            "truncation": st.mean(r["truncated"] for r in normal),
            "weak_ok_c1_rejected": sum(weak(r) and not c1(r) for r in normal)}


def main():
    print("S1 · train rollouts (30 lần sinh x 32 mẫu)")
    for name, path in (("weak", "results/extra-weak/weak_rollouts.jsonl"),
                       ("grpo (C1)", "results/own/grpo_rollouts.jsonl")):
        print(" ", name, json.dumps(train_rates(read(path)), ensure_ascii=False))
    print("S1 · dev (160 bài x 4 mẫu)")
    dev = read("results/own/dev.jsonl")
    print("  weak", json.dumps(dev_rates(read("results/extra-weak/dev_weak.jsonl"))))
    for name in ("grpo", "base"):
        print(" ", name, json.dumps(dev_rates([r for r in dev if r["checkpoint"] == name])))

    print("S2 · online_sampling")
    manifest = json.loads(Path("results/abl_online_sampling/manifest.json").read_text(encoding="utf-8"))
    events = manifest["train"]["grpo"]["dynamic_sampling"]
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    print("  steps", len(events), "need/step", events[0]["need"], "generated", generated, "kept", kept,
          "filled", filled, "discarded", generated - kept - filled)
    print("  rounds mean", st.mean(e["rounds"] for e in events),
          "steps at max rounds", sum(e["rounds"] == 3 for e in events),
          "steps with filled", sum(bool(e["filled"]) for e in events))
    print("  first5 kept", [len(e["kept"]) for e in events[:5]], "filled", [len(e["filled"]) for e in events[:5]])
    print("  last5 kept", [len(e["kept"]) for e in events[-5:]], "filled", [len(e["filled"]) for e in events[-5:]])
    for name, path in (("grpo", "results/own/grpo_log.jsonl"), ("online", "results/abl_online_sampling/grpo_log.jsonl")):
        rows = read(path)
        out = {}
        for key in ("correctness", "entropy", "completions/mean_length"):
            values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            out[key] = (round(st.mean(values), 4), round(st.mean(values[:5]), 4), round(st.mean(values[-5:]), 4))
        print(" ", name, "(mean, first5, last5)", out)
    grpo_wall = json.loads(Path("results/own/manifest.json").read_text(encoding="utf-8"))["train"]["grpo"]["wall_seconds"]
    print("  wall seconds grpo", round(grpo_wall, 1), "online", round(manifest["train"]["grpo"]["wall_seconds"], 1))


if __name__ == "__main__":
    main()
