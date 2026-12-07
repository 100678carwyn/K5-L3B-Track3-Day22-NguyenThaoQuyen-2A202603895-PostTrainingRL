"""Select native precision without enabling emulated bfloat16."""


def select_precision(capability, bf16_supported, requested="auto"):
    if requested == "cpu":
        return "fp32"
    native = capability >= (8, 0) and bf16_supported
    if requested == "bf16" and not native:
        raise ValueError("GPU không hỗ trợ bf16 nguyên bản.")
    if requested == "fp16":
        return "fp16"
    return "bf16" if native else "fp16"


def cuda_precision(torch, requested="auto"):
    if not torch.cuda.is_available():
        if requested not in {"auto", "cpu"}:
            raise ValueError("CUDA không khả dụng.")
        return "fp32"
    return select_precision(torch.cuda.get_device_capability(),
                            torch.cuda.is_bf16_supported(including_emulation=False),
                            requested)
