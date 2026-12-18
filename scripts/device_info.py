"""Records the GPU this run used and its theoretical peaks, to results/device.json.

Peak FP32 = SMs x FP32 lanes per SM x 2 (FMA) x max SM clock, using the clock
nvidia-smi reports. Peak FP16 tensor = SMs x dense FP16 FMA/clk/SM x 2 x clock
where the per-SM figure is known (Turing, Ampere A100). Bandwidth is not
computed here: plots.py uses the copy bandwidth measured by build/bench.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

# FP32 lanes per SM by compute capability (CUDA C Programming Guide, arithmetic throughput table).
FP32_LANES = {(7, 0): 64, (7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 7): 128, (8, 9): 128, (9, 0): 128}
# Dense FP16 tensor-core FMA per clock per SM with FP32 accumulate.
TENSOR_FMA = {(7, 0): 512, (7, 5): 512, (8, 0): 1024}


def smi(field: str) -> str:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""


def main(out_path: str = "results/device.json") -> None:
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU")
    p = torch.cuda.get_device_properties(0)
    cc = (p.major, p.minor)
    clock = smi("clocks.max.sm")
    clock_mhz = float(clock) if clock else None
    info = {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "memory_gib": round(p.total_memory / 2**30, 1),
        "max_sm_clock_mhz": clock_mhz,
        "driver": smi("driver_version"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }
    if clock_mhz and cc in FP32_LANES:
        info["peak_fp32_gflops"] = round(p.multi_processor_count * FP32_LANES[cc] * 2 * clock_mhz / 1e3, 1)
    if clock_mhz and cc in TENSOR_FMA:
        info["peak_fp16_tensor_gflops"] = round(p.multi_processor_count * TENSOR_FMA[cc] * 2 * clock_mhz / 1e3, 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
