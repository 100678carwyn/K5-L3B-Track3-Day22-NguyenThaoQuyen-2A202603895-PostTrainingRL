import os
import subprocess
import sys

import pytest

from rlvr.evidence import read_json


@pytest.mark.smoke
def test_two_step_grpo_tiny_model(tmp_path):
    pytest.importorskip("torch", reason="Cài requirements-smoke.lock để chạy trainer CPU.")
    pytest.importorskip("trl", reason="Cần TRL trong môi trường smoke.")
    from huggingface_hub import try_to_load_from_cache
    from gpu.run import TINY_MODEL, TINY_REVISION

    if (os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("LAB_DENY_NETWORK") == "1") and not isinstance(
            try_to_load_from_cache(TINY_MODEL, "config.json", revision=TINY_REVISION), str):
        pytest.skip("Chưa tải mô hình tiny cho smoke ngoại tuyến.")
    result = subprocess.run([sys.executable, "-m", "gpu.run", "--action", "smoke", "--precision", "cpu",
                             "--run-dir", str(tmp_path), "--adapter-dir", str(tmp_path / "adapters")],
                            capture_output=True, text=True, timeout=180, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert result.returncode == 0, f"Trainer CPU không hoàn tất. {result.stderr}"
    evidence = read_json(tmp_path / "smoke/manifest.json")["train"]["grpo"]
    assert evidence["config"]["max_steps"] == 2, "Smoke cần đúng hai bước tối ưu."
    assert (tmp_path / "adapters/smoke/adapter_model.safetensors").is_file(), "Smoke cần lưu adapter."
