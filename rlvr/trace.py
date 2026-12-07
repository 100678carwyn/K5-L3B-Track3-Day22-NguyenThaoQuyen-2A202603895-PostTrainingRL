"""Replay raw groups against recorded trainer rewards and advantages."""

from collections import defaultdict

from .evidence import load_manifest, read_jsonl, require_manifest_files, source_dir, write_json


def trace_run(source="own", run_dir="results/own", output="results/trace.json"):
    from . import rewards
    from .objectives import group_advantages
    from .profiles import reward_setup

    manifest = load_manifest(source, run_dir)
    directory = source_dir(source, run_dir)
    trace = {"source": source, "profiles": {}}
    for variant in ("grpo", "dapo"):
        require_manifest_files(manifest, f"{variant}_rollouts.jsonl")
        train_meta = manifest["train"][variant]
        config = train_meta["config"]
        names, weights = reward_setup(variant)
        grouped = defaultdict(list)
        for row in read_jsonl(directory / f"{variant}_rollouts.jsonl"):
            grouped[row["generation"], row["group"]].append(row)
        requested = train_meta.get("trace_groups")
        if requested is None:
            requested = []
            for mixed in (True, False):
                candidates = [(abs(group[0]["step"] - 10), key) for key, group in grouped.items()
                              if (len({row["reward"] for row in group}) > 1) == mixed]
                if not candidates:
                    raise ValueError(f"Không có đủ nhóm đồng điểm và hỗn hợp cho {variant}.")
                requested.append(list(min(candidates)[1]))
        if len(requested) != 2 or requested[0] == requested[1]:
            raise ValueError(f"Cần đúng hai nhóm rollout khác nhau cho {variant}.")
        trace["profiles"][variant] = []
        for mixed, key in zip((True, False), requested, strict=True):
            group = sorted(grouped[tuple(key)], key=lambda row: row["sample_idx"])
            size = config["num_generations"]
            if len(group) != size or [row["sample_idx"] for row in group] != list(range(size)):
                raise ValueError(f"Nhóm rollout thiếu mẫu: {variant} {key}")
            if len({row["id"] for row in group}) != 1:
                raise ValueError(f"Nhóm rollout lẫn ID: {variant} {key}")
            if (len({row["reward"] for row in group}) > 1) != mixed:
                raise ValueError(f"Trace cần một nhóm hỗn hợp rồi một nhóm đồng điểm: {variant}.")
            kwargs = {"completions": [[{"role": "assistant", "content": row["text"]}] for row in group],
                      "answer": [row["answer"] for row in group],
                      "completion_ids": [row["completion_ids"] for row in group],
                      "eos_token_id": train_meta["eos_token_id"],
                      "eos_token_ids": train_meta.get("eos_token_ids"),
                      "max_len": config["max_completion_length"]}
            components = {name: getattr(rewards, name)(**kwargs) for name in names}
            totals = [sum(components[name][i] * weight for name, weight in zip(names, weights, strict=True))
                      for i in range(size)]
            advantages, frac = group_advantages(totals, size)
            evidence = []
            for i, row in enumerate(group):
                expected = row["rewards"]
                calculated = {name: scores[i] for name, scores in components.items()}
                if (expected != calculated or abs(row["reward"] - totals[i]) > 1e-9 or
                        abs(row["advantage"] - advantages[i]) > 1e-6):
                    raise ValueError(f"Reward hoặc advantage lệch ở {variant} {row['id']} mẫu {i}.")
                evidence.append(row | {"computed_rewards": calculated, "computed_advantage": advantages[i]})
            trace["profiles"][variant].append({
                "id": group[0]["id"], "rollout_step": group[0]["step"], "generation": key[0],
                "group": key[1], "frac_reward_zero_std": frac, "samples": evidence,
            })
    write_json(output, trace)
    return trace
