"""Check CUDA, wheel architecture and a real half-precision operation."""

import argparse
import importlib.metadata as metadata
import importlib.util
import platform

from labkit.device import cuda_precision
from rlvr.evidence import write_json

PACKAGES = ("torch", "trl", "transformers", "peft", "datasets", "accelerate", "PyYAML")


def versions():
    return {name: metadata.version(name) for name in PACKAGES}


def inspect(precision="auto"):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("Không tìm thấy GPU CUDA.")
    name = torch.cuda.get_device_name()
    major, minor = torch.cuda.get_device_capability()
    selected = cuda_precision(torch, precision)
    arches = torch.cuda.get_arch_list()
    if not any(arch.startswith(f"sm_{major}") and int(arch[3:]) <= 10 * major + minor
               for arch in arches if arch[3:].isdigit()):
        raise ValueError(f"Wheel torch thiếu kiến trúc tương thích sm_{major}{minor}.")
    dtype = getattr(torch, {"fp16": "float16", "bf16": "bfloat16"}[selected])
    if (major, minor) < (8, 0) and importlib.util.find_spec("fla") is not None:
        raise ValueError("Gỡ flash-linear-attention trên GPU trước Ampere (T4/P100): kernel backward Gated "
                         "DeltaNet cần > 64 KB shared memory. Chạy: pip uninstall -y flash-linear-attention fla-core")
    tensor = torch.ones((16, 16), device="cuda", dtype=dtype)
    if (tensor @ tensor)[0, 0].item() != 16:
        raise ValueError("Phép nhân GPU kiểm tra cho kết quả sai.")
    return {"gpu": name, "arch": f"sm_{major}{minor}", "precision": selected,
            "wheel_arches": arches, "versions": versions(), "python": platform.python_version()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--output")
    args = parser.parse_args()
    try:
        report = inspect(args.precision)
    except (ImportError, ValueError, RuntimeError) as error:
        print(f"GPU chưa sẵn sàng: {error}")
        return 1
    if args.output:
        write_json(args.output, report)
    print(f"{report['gpu']} {report['arch']} precision={report['precision']} "
          f"trl={report['versions']['trl']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
