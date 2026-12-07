"""Optional API baseline using the same prompts and C1 scoring."""

from collections import defaultdict
from statistics import mean

from .evidence import read_jsonl, write_json
from .llm_client import LLMClient
from .prompting import DECODING
from .taskgen import generate_rows


def run_baseline(split, output, *, client=None, tasks=None):
    from .metrics import pass_at_k
    from .verifiers import parse_final_line, verify_final_line

    client = client or LLMClient()
    if tasks is None:
        provenance = read_jsonl("data/base_passrate.jsonl")[0]["provenance"]
        tasks = [row for row in generate_rows(provenance["seed"], provenance["difficulty"])
                 if row["split"] == split]
    groups = defaultdict(list)
    for task in tasks:
        values = []
        for index in range(DECODING["n"] + 1):
            greedy = index == DECODING["n"]
            row = client.complete(task["prompt"], temperature=0 if greedy else DECODING["temperature"],
                                  max_tokens=DECODING["max_new_tokens"], seed=DECODING["seed"] + index,
                                  sample_idx=index)
            values.append((verify_final_line(row["text"], task["answer"], row["truncated"]),
                           parse_final_line(row["text"]) is not None, row["truncated"]))
        groups[task["family"]].append(values)

    def summary(prompt_values):
        return {
            "pass_at_1": mean(pass_at_k(4, int(sum(value[0] for value in group[:4])), 1) for group in prompt_values),
            "pass_at_4": mean(pass_at_k(4, int(sum(value[0] for value in group[:4])), 4) for group in prompt_values),
            "greedy_accuracy": mean(group[4][0] for group in prompt_values),
            "format_rate": mean(value[1] for group in prompt_values for value in group),
            "truncation_rate": mean(value[2] for group in prompt_values for value in group),
        }

    result = {"source": client.mode, "model": client.model, "split": split, "decoding": DECODING,
              "checkpoints": {"api": summary([group for family in groups.values() for group in family])},
              "by_family": {family: summary(group) for family, group in sorted(groups.items())}}
    write_json(output, result)
    return result
