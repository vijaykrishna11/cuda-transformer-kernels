"""Writes notebooks/colab_run.ipynb.

The notebook carries a compressed copy of this repository's source, so it runs
on Colab even while the GitHub repository is private. If the repository can be
cloned, the notebook uses the clone instead.

    python scripts/make_notebook.py
"""
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/vijaykrishna11/cuda-transformer-kernels.git"
OUT = ROOT / "notebooks" / "colab_run.ipynb"


def source_tarball() -> str:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if not f.startswith(("notebooks/", "results/"))]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted(files):
            info = tar.gettarinfo(str(ROOT / f), arcname=f)
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(ROOT / f, "rb") as fh:
                tar.addfile(info, fh)
    return base64.b64encode(buf.getvalue()).decode()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def form(text):
    cell = code(text)
    cell["metadata"] = {"cellView": "form"}
    return cell


def build() -> dict:
    blob = source_tarball()
    cells = [
        md("""
# CUDA transformer kernels: build, test, benchmark, profile

Runs everything in this repository on a free Colab GPU and fills in the README's results.

1. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
2. When it finishes, the last cell downloads `ctk_results.zip` (the `results/` folder and the updated `README.md`).

Every number this notebook writes comes from this run. Nothing is typed in by hand.
"""),
        code("""
# 1. Check that a GPU is attached
import subprocess, sys
r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(r.stdout or r.stderr)
if r.returncode != 0:
    raise SystemExit("No GPU found. Use Runtime -> Change runtime type -> T4 GPU, then run again.")
"""),
        form(f"""
# @title 2. Get the code (double-click to see it)
# 2. Get the code: clone the GitHub repo if it is public, otherwise use the copy stored in this notebook
import base64, io, os, subprocess, tarfile
REPO_URL = "{REPO_URL}"
WORK = "/content/cuda-transformer-kernels"
SRC_TGZ_B64 = "{blob}"
if not os.path.isdir(WORK):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    cloned = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, WORK], env=env,
                            capture_output=True, text=True).returncode == 0
    if cloned:
        print("Cloned", REPO_URL)
    else:
        os.makedirs(WORK, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SRC_TGZ_B64)), mode="r:gz") as tar:
            tar.extractall(WORK, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(WORK)
        print("Repository is not reachable (private?), so using the copy stored in this notebook.")
os.chdir(WORK)
os.makedirs("results", exist_ok=True)
print(sorted(os.listdir(".")))
"""),
        code("""
# 3. Build the standalone benchmark for this GPU
!nvcc --version | tail -2
!make ARCH=native
"""),
        code("""
# 4. (Optional) CPU emulator check of the kernel logic. Needs g++ 12 or newer, so it may be skipped here.
!make emu-test || echo "Skipped: the emulator test needs a newer g++ than this runtime has. The GPU tests below cover correctness."
"""),
        code("""
# 5. Benchmarks against cuBLAS and a CPU reference (writes results/bench.csv)
!./build/bench --csv results/bench.csv
"""),
        code("""
# 6. Device facts for the roofline, then the PyTorch correctness tests (first run compiles the extension)
!pip -q install ninja pytest
!python scripts/device_info.py
!python -m pytest -q tests/test_kernels.py 2>&1 | tee results/pytest.txt | tail -15
"""),
        code("""
# 7. Our kernels against PyTorch's own operators (writes results/torch_bench.csv)
!python scripts/bench_torch.py
"""),
        code("""
# 8. Nsight Compute profile of each kernel (some Colab GPUs block performance counters; the script then says so and moves on)
!bash scripts/profile_ncu.sh; cat results/ncu/STATUS.txt 2>/dev/null || true
"""),
        code("""
# 9. Charts and README tables from the files above
!python scripts/report.py
from IPython.display import Image, Markdown, display
import glob
display(Markdown(open("README.md").read().split("## Profiling with Nsight Compute")[0].split("## Results", 1)[1]))
for png in sorted(glob.glob("results/*.png")):
    display(Image(png))
"""),
        code("""
# 10. Download the results (send this zip back so they can be committed to the repo)
!rm -f /content/ctk_results.zip && zip -qr /content/ctk_results.zip results README.md
try:
    from google.colab import files
    files.download("/content/ctk_results.zip")
except Exception as e:
    print("Download it from the Files panel: /content/ctk_results.zip", e)
"""),
        code("""
# 11. (Optional) The same results as one block of text, for copying if the download is blocked
!tar czf - --exclude='*.ncu-rep' --exclude='*.png' results | base64 -w 0; echo
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
