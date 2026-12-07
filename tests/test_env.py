import importlib.metadata
import sys

from labkit.device import cuda_precision, select_precision
from rlvr.check_run import PINS
from rlvr.evidence import read_json, verify_files


def test_python_version():
    assert (3, 11) <= sys.version_info[:2] < (3, 14), "Dùng Python 3.12 cho môi trường tham chiếu."


def test_pinned_versions():
    for name, value in PINS.items():
        assert importlib.metadata.version(name) == value, f"Cài {name}=={value} theo requirements.lock."


def test_fixture_hashes():
    verify_files(".", read_json("data/expected/public.json")["fixture_sha256"])


def test_select_precision_t4_fp16():
    assert select_precision((7, 5), False) == "fp16", "T4 cần fp16."


def test_select_precision_ampere_bf16():
    assert select_precision((8, 6), True) == "bf16", "Ampere có bf16 nguyên bản."


def test_bf16_emulation_ignored():
    class CUDA:
        def is_available(self):
            return True

        def get_device_capability(self):
            return (7, 5)

        def is_bf16_supported(self, including_emulation=True):
            assert including_emulation is False, "Tắt hỗ trợ bf16 giả lập khi kiểm GPU."
            return including_emulation

    class FakeTorch:
        cuda = CUDA()

    assert cuda_precision(FakeTorch) == "fp16", "Khả năng giả lập không chọn bf16."
