"""GRPOTrainer subclass that runs DAPO online Dynamic Sampling with the learner's DynamicSampler.

TRL 1.19.0 chỉ lọc nhóm zero-std khi log, không lấy mẫu lại. Lớp này bọc
`_generate_and_score_completions`: sinh một vòng, đưa reward từng nhóm cho
`rlvr.dynamic_sampling.DynamicSampler`, sinh thêm prompt mới cho tới khi đủ nhóm có
tín hiệu hoặc hết vòng, rồi ghép lại đúng kích thước batch sinh mà TRL chờ.
Mỗi vòng thêm tốn thời gian sinh: `ds/rounds` và `ds/groups_generated` ghi lại chi phí đó.
"""

import random

from rlvr.dynamic_sampling import DynamicSampler


def _pad_cat(torch, tensors, side, value):
    width = max(t.shape[1] for t in tensors)
    padded = []
    for tensor in tensors:
        gap = width - tensor.shape[1]
        if gap:
            fill = torch.full((tensor.shape[0], gap), value, dtype=tensor.dtype, device=tensor.device)
            tensor = torch.cat([fill, tensor] if side == "left" else [tensor, fill], dim=1)
        padded.append(tensor)
    return torch.cat(padded, dim=0)


def merge_groups(torch, groups, pad_id):
    """Ghép các dict tensor của từng nhóm; prompt đệm trái, completion đệm phải như TRL."""
    merged = {}
    for key in groups[0]:
        values = [group[key] for group in groups]
        first = values[0]
        if not torch.is_tensor(first) or first.dim() == 0:
            merged[key] = first
        elif first.dim() == 1:
            merged[key] = torch.cat(values, dim=0)
        elif key.startswith("prompt"):
            merged[key] = _pad_cat(torch, values, "left", pad_id if key == "prompt_ids" else 0)
        else:
            fill = pad_id if key == "completion_ids" else (-1 if key == "sampling_mask" else 0)
            merged[key] = _pad_cat(torch, values, "right", fill)
    # DAPO chuẩn hóa theo số token hợp lệ của cả batch sinh: đếm lại sau khi ghép.
    merged["num_items_in_batch"] = merged["completion_mask"].sum()
    return merged


def make_trainer_class(base):
    import torch

    class DynamicSamplingTrainer(base):
        def __init__(self, *args, ds_max_rounds=3, ds_seed=22, **kwargs):
            super().__init__(*args, **kwargs)
            self.ds_max_rounds = ds_max_rounds
            self._ds_rng = random.Random(ds_seed)
            self.ds_events = []

        def _fresh_inputs(self, n_prompts):
            data = self.train_dataset
            rows = [data[self._ds_rng.randrange(len(data))] for _ in range(n_prompts)]
            return [row for row in rows for _ in range(self.num_generations)]

        def _generate_and_score_completions(self, inputs, *args, **kwargs):
            if not self.model.training:
                return super()._generate_and_score_completions(inputs, *args, **kwargs)
            G = self.num_generations
            sampler = DynamicSampler(len(inputs) // G, self.ds_max_rounds)
            pool, batch, round_groups = [], inputs, []
            while True:
                output = super()._generate_and_score_completions(batch, *args, **kwargs)
                size = len(batch)
                round_groups.append(size // G)
                # Advantage theo nhóm bằng 0 ở mọi phần tử đúng khi nhóm đồng điểm (scale_rewards="group").
                advantages = output["advantages"].view(-1, G).tolist()
                for g in range(len(advantages)):
                    rows = slice(g * G, (g + 1) * G)
                    pool.append({key: value[rows] if torch.is_tensor(value) and value.dim() >= 1
                                 and value.shape[0] == size else value for key, value in output.items()})
                sampler.offer(advantages)
                if sampler.done():
                    break
                batch = self._fresh_inputs(sampler.missing())
            plan = dict(sampler.take(), round_groups=round_groups)
            chosen = plan["kept"] + plan["filled"]
            if len(chosen) != sampler.need:
                raise RuntimeError(f"Dynamic Sampling chỉ ghép được {len(chosen)}/{sampler.need} nhóm.")
            merged = merge_groups(torch, [pool[i] for i in chosen], self._tokenizer.pad_token_id)
            self.ds_events.append(plan)
            metrics = self._metrics["train"]
            metrics["ds/rounds"].append(plan["rounds"])
            metrics["ds/groups_generated"].append(plan["groups_generated"])
            metrics["ds/signal_rate"].append(plan["signal_rate"])
            return merged

    return DynamicSamplingTrainer
