from labkit.device import select_precision
from rlvr.evidence import read_json
from rlvr.profiles import build_profile, reward_setup


def check_shared_fields(config):
    shared = read_json("tests/fixtures/cp3/profile_fields.json")
    assert all(config.get(key) == value for key, value in shared.items()), "Đối chiếu các trường chung của hai profile."


def test_profile_fields_grpo(implement):
    config = implement(build_profile, "grpo", "out", 33)
    check_shared_fields(config)
    assert (config["loss_type"], config["epsilon"], config["epsilon_high"],
            config["mask_truncated_completions"], config["seed"], config["output_dir"]) == (
        "grpo", 0.2, 0.2, False, 33, "out"), "Giữ clip đối xứng và không bật mask cắt cho GRPO."
    assert implement(reward_setup, "grpo") == (["correctness_reward", "format_reward"], [1.0, 1.0]), "GRPO cần hai reward."


def test_profile_fields_dapo(implement):
    config = implement(build_profile, "dapo", "out")
    check_shared_fields(config)
    assert (config["loss_type"], config["epsilon"], config["epsilon_high"],
            config["mask_truncated_completions"]) == ("dapo", 0.2, 0.28, True), "Bật Clip-Higher và mask cắt cho DAPO."
    assert implement(reward_setup, "dapo") == (
        ["correctness_reward", "format_reward", "overlong_penalty"], [1.0] * 3), "DAPO thêm phạt mềm."


def test_batch_divisible_by_G(implement):
    config = implement(build_profile, "dapo", "out")
    total = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    assert total == 32 and total % config["num_generations"] == 0, "Batch sinh có 32 mẫu và chia hết cho G."


def test_no_bf16_on_t4(implement):
    config = implement(build_profile, "grpo", "out")
    assert config.get("bf16") is False and select_precision((7, 5), True) == "fp16", "Không bật bf16 trên T4."
