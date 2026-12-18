"""Turns the CSVs from a real run into charts and README tables.

    python scripts/report.py            # reads results/, rewrites the RESULTS blocks in README.md

Inputs (whichever exist):
  results/device.json        scripts/device_info.py
  results/bench.csv          build/bench --csv
  results/torch_bench.csv    scripts/bench_torch.py
  results/ncu/*.csv          scripts/profile_ncu.sh
  results/pytest.txt         pytest summary line

Only measured values are written. A block with no input data says so.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
README = ROOT / "README.md"

# Reference palette (validated categorical slots 1-3) and text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

GEMM_ORDER = ["naive", "smem_tiled", "reg_tiled_2d", "vectorized"]
SOFTMAX_ORDER = ["naive", "block_reduce", "online"]
LN_ORDER = ["naive", "block_reduce", "warp_registers"]


# --------------------------------------------------------------------------- loading
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(s) -> float | None:
    # Nsight Compute writes numbers with thousands separators ("57,119,008").
    try:
        return float(s.replace(",", "")) if isinstance(s, str) else float(s)
    except (TypeError, ValueError):
        return None


def load_ncu() -> tuple[str, list[dict]]:
    d = RES / "ncu"
    status = (d / "STATUS.txt").read_text().strip() if (d / "STATUS.txt").exists() else ""
    rows = []
    for p in sorted(d.glob("*.csv")) if d.exists() else []:
        with open(p, newline="") as f:
            data = list(csv.reader(f))
        if len(data) < 3:
            continue
        header, units = data[0], data[1]
        for rec in data[2:]:
            if len(rec) != len(header):
                continue
            row = {"label": p.stem}
            for h, u, v in zip(header, units, rec):
                row[h] = v
                row[h + "@unit"] = u
            rows.append(row)
    return status, rows


# --------------------------------------------------------------------------- formatting
def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def fmt(v: float | None, nd: int = 1) -> str:
    return "n/a" if v is None else f"{v:,.{nd}f}"


def check_mark(row: dict) -> str:
    st = row.get("status", "")
    if st == "PASS":
        return f"pass ({float(row['rel_err']):.1e})"
    if st == "FAIL":
        return f"**FAIL** ({float(row['rel_err']):.1e})"
    return st.lower()


# --------------------------------------------------------------------------- sections
def device_block(dev: dict, bench: list[dict]) -> str:
    if not dev and not bench:
        return "_Not run yet. Run `notebooks/colab_run.ipynb` on a GPU to fill this in._"
    bw = {r["algo"]: fnum(r["gbps"]) for r in bench if r["op"] == "bandwidth"}
    rows = []
    if dev:
        rows += [
            ["GPU", f"{dev.get('name')} (compute capability {dev.get('compute_capability')}, "
                    f"{dev.get('sm_count')} SMs, {dev.get('memory_gib')} GiB)"],
            ["Max SM clock", f"{fmt(dev.get('max_sm_clock_mhz'), 0)} MHz"],
            ["Peak FP32 (computed)", f"{fmt(dev.get('peak_fp32_gflops'), 0)} GFLOP/s"],
        ]
        if dev.get("peak_fp16_tensor_gflops"):
            rows.append(["Peak FP16 tensor (computed)", f"{fmt(dev['peak_fp16_tensor_gflops'], 0)} GFLOP/s"])
        rows += [["Driver / PyTorch / CUDA", f"{dev.get('driver')} / {dev.get('torch')} / {dev.get('torch_cuda')}"]]
    if bw:
        rows.append(["Measured copy bandwidth", f"{fmt(bw.get('copy_kernel'))} GB/s (float4 copy kernel), "
                                                f"{fmt(bw.get('cudaMemcpyD2D'))} GB/s (cudaMemcpy)"])
    rows.append(["Report generated", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")])
    return md_table(["", ""], rows)


def gemm_block(bench: list[dict]) -> str:
    g = [r for r in bench if r["op"] == "sgemm"]
    if not g:
        return "_Not run yet._"
    shapes = sorted({r["shape"] for r in g}, key=lambda s: int(s.split("x")[0]))
    by = {(r["algo"], r["shape"]): r for r in g}
    header = ["Kernel"] + [f"{s.split('x')[0]}³ GFLOP/s (% of cuBLAS)" for s in shapes] + ["Check at largest size"]
    rows = []
    for algo in GEMM_ORDER + ["cublas"]:
        cells = [f"`{algo}`" if algo != "cublas" else "cuBLAS `cublasSgemm`"]
        for s in shapes:
            r, ref = by.get((algo, s)), by.get(("cublas", s))
            if not r:
                cells.append("–")
                continue
            gf, rg = fnum(r["gflops"]), fnum(ref["gflops"]) if ref else None
            pct = f" ({gf / rg * 100:.0f}%)" if gf and rg and algo != "cublas" else ""
            cells.append(f"{fmt(gf, 0)}{pct}")
        last = by.get((algo, shapes[-1]))
        cells.append(check_mark(last) if last else "–")
        rows.append(cells)
    return md_table(header, rows)


def hgemm_block(bench: list[dict]) -> str:
    g = [r for r in bench if r["op"] == "hgemm"]
    if not g:
        return "_Not run yet._"
    shapes = sorted({r["shape"] for r in g}, key=lambda s: int(s.split("x")[0]))
    by = {(r["algo"], r["shape"]): r for r in g}
    header = ["Kernel"] + [f"{s.split('x')[0]}³ TFLOP/s" for s in shapes] + ["Check at largest size"]
    rows = []
    for algo, label in [("wmma", "`wmma` (ours)"), ("cublas_fp16", "cuBLAS `cublasGemmEx` FP16")]:
        cells = [label]
        for s in shapes:
            r = by.get((algo, s))
            cells.append(fmt(fnum(r["gflops"]) / 1e3, 2) if r else "–")
        last = by.get((algo, shapes[-1]))
        cells.append(check_mark(last) if last else "–")
        rows.append(cells)
    return md_table(header, rows)


def membound_block(bench: list[dict], op: str, order: list[str]) -> str:
    g = [r for r in bench if r["op"] == op]
    if not g:
        return "_Not run yet._"
    bw = next((fnum(r["gbps"]) for r in bench if r["op"] == "bandwidth" and r["algo"] == "copy_kernel"), None)
    shapes = list(dict.fromkeys(r["shape"] for r in g))
    by = {(r["algo"], r["shape"]): r for r in g}
    suffix = " (% of copy)" if bw else ""
    header = ["Kernel"] + [f"{s} GB/s{suffix}" for s in shapes] + ["Check"]
    rows = []
    for algo in order:
        cells = [f"`{algo}`"]
        for s in shapes:
            r = by.get((algo, s))
            if not r:
                cells.append("–")
                continue
            gb = fnum(r["gbps"])
            cells.append(f"{fmt(gb, 0)}" + (f" ({gb / bw * 100:.0f}%)" if bw and gb else ""))
        worst = max((by[(algo, s)] for s in shapes if (algo, s) in by), key=lambda r: float(r["rel_err"]), default=None)
        cells.append(check_mark(worst) if worst else "–")
        rows.append(cells)
    return md_table(header, rows)


def attention_block(bench: list[dict]) -> str:
    g = [r for r in bench if r["op"] == "attention"]
    chk = [r for r in bench if r["op"] == "attn_check"]
    if not g:
        return "_Not run yet._"
    shapes = list(dict.fromkeys(r["shape"] for r in g))
    by = {(r["algo"], r["shape"]): r for r in g}
    header = ["Shape (BH x N x D)", "naive ms", "flash ms", "speed-up", "flash GFLOP/s", "flash vs naive"]
    rows = []
    for s in shapes:
        n, f = by.get(("naive", s)), by.get(("flash", s))
        nm, fm = fnum(n["ms"]) if n else None, fnum(f["ms"]) if f else None
        rows.append([s.replace("_causal", ", causal"), fmt(nm, 3), fmt(fm, 3),
                     f"{nm / fm:.1f}x" if nm and fm else "–", fmt(fnum(f["gflops"]) if f else None, 0),
                     check_mark(f) if f else "–"])
    out = md_table(header, rows)
    if chk:
        out += "\n\nAgainst a float64 CPU reference (2 x 128 x 64): " + ", ".join(
            f"{r['algo']}{' causal' if 'causal' in r['shape'] else ''} {check_mark(r)}" for r in chk)
    return out


def torch_block(tb: list[dict]) -> str:
    if not tb:
        return "_Not run yet._"
    groups = defaultdict(dict)
    for r in tb:
        groups[(r["op"], r["shape"])][r["impl"]] = fnum(r["ms"])
    rows = []
    for (op, shape), impls in groups.items():
        theirs = {k: v for k, v in impls.items() if not k.startswith("ctk.")}
        ours = {k: v for k, v in impls.items() if k.startswith("ctk.") and v}
        if not theirs or not ours:
            continue
        tname, tms = next(iter(theirs.items()))
        oname, oms = min(ours.items(), key=lambda kv: kv[1])
        ratio = tms / oms if tms and oms else None
        rows.append([op, shape.replace("_causal", ", causal"), f"`{oname[4:]}` {fmt(oms, 3)}", f"`{tname}` {fmt(tms, 3)}",
                     f"{ratio:.2f}x" if ratio else "–"])
    return md_table(["Op", "Shape", "Our best (ms)", "PyTorch (ms)", "PyTorch time / ours"], rows) + (
        "\n\nA value above 1.00x means our kernel was faster on this run.")


def ncu_block(status: str, rows: list[dict]) -> str:
    if not rows:
        if status:
            return f"_Nsight Compute did not produce data on this run: {status}_"
        return "_Not run yet._"

    def val(r, key, scale=1.0, nd=1):
        v = fnum(r.get(key))
        return fmt(v * scale, nd) if v is not None else "n/a"

    def time_us(r):
        v, u = fnum(r.get("gpu__time_duration.sum")), r.get("gpu__time_duration.sum@unit", "")
        mult = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3,
                "s": 1e6, "second": 1e6}.get(u, None)
        return fmt(v * mult, 1) if v is not None and mult else "n/a"

    def mb(r, key):
        v, u = fnum(r.get(key)), r.get(key + "@unit", "")
        mult = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3, "KB": 1e-3, "MB": 1.0, "GB": 1e3}.get(u)
        return v * mult if v is not None and mult is not None else None

    out = []
    for r in rows:
        rd, wr = mb(r, "dram__bytes_read.sum"), mb(r, "dram__bytes_write.sum")
        out.append([
            f"`{r['label']}`", time_us(r),
            val(r, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
            val(r, "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
            val(r, "sm__warps_active.avg.pct_of_peak_sustained_active"),
            val(r, "launch__registers_per_thread", nd=0),
            f"{val(r, 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum', nd=0)} / "
            f"{val(r, 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum', nd=0)}",
            fmt(rd + wr, 1) if rd is not None and wr is not None else "n/a",
        ])
    return md_table(["Kernel", "Time (µs)", "SM throughput %", "Memory throughput %", "Achieved occupancy %",
                     "Registers/thread", "Smem bank conflicts ld / st", "DRAM MB"], out)


# FLOP of the launch each Nsight Compute profile captured (see scripts/profile_ncu.sh).
NCU_FLOP = {
    "sgemm_naive": 2.0 * 2048**3, "sgemm_smem_tiled": 2.0 * 2048**3,
    "sgemm_reg_tiled_2d": 2.0 * 2048**3, "sgemm_vectorized": 2.0 * 2048**3,
    "attention_flash": 4.0 * 32 * 512 * 512 * 64,
}


def _ncu_seconds(r: dict) -> float | None:
    v, u = fnum(r.get("gpu__time_duration.sum")), r.get("gpu__time_duration.sum@unit", "")
    mult = {"ns": 1e-9, "nsecond": 1e-9, "us": 1e-6, "usecond": 1e-6, "ms": 1e-3, "msecond": 1e-3,
            "s": 1.0, "second": 1.0}.get(u)
    return v * mult if v is not None and mult else None


def _ncu_bytes(r: dict, key: str) -> float | None:
    v, u = fnum(r.get(key)), r.get(key + "@unit", "")
    mult = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "KB": 1e3, "MB": 1e6, "GB": 1e9}.get(u)
    return v * mult if v is not None and mult is not None else None


# Benchmark row that matches each profiled launch, for its timed throughput.
NCU_BENCH = {
    "sgemm_naive": ("sgemm", "naive", "2048x2048x2048"),
    "sgemm_smem_tiled": ("sgemm", "smem_tiled", "2048x2048x2048"),
    "sgemm_reg_tiled_2d": ("sgemm", "reg_tiled_2d", "2048x2048x2048"),
    "sgemm_vectorized": ("sgemm", "vectorized", "2048x2048x2048"),
    "attention_flash": ("attention", "flash", "32x512x64"),
}


def roofline_points(bench: list[dict], ncu_rows: list[dict]):
    """Arithmetic intensity from the DRAM bytes Nsight Compute measured, throughput from the timed benchmark.

    Nsight Compute locks the clocks to base while it profiles, so its own kernel times run slower than the
    benchmark's; the bytes moved do not depend on the clock, so intensity is taken from it.
    """
    timed = {(r["op"], r["algo"], r["shape"]): fnum(r["gflops"]) for r in bench}
    pts = []
    for r in ncu_rows:
        flop = NCU_FLOP.get(r["label"])
        rd, wr = _ncu_bytes(r, "dram__bytes_read.sum"), _ncu_bytes(r, "dram__bytes_write.sum")
        gf = timed.get(NCU_BENCH.get(r["label"], ()))
        if not gf:
            t = _ncu_seconds(r)
            gf = flop / t / 1e9 if flop and t else None
        if flop and gf and rd is not None and wr is not None and rd + wr > 0:
            name = "flash attn" if r["label"].startswith("attention") else r["label"].replace("sgemm_", "")
            color = AQUA if r["label"].startswith("attention") else BLUE
            pts.append((name, flop / (rd + wr), gf, color))
    if pts:
        return pts, "DRAM traffic measured by Nsight Compute"
    for r in bench:
        gf, gb = fnum(r["gflops"]), fnum(r["gbps"])
        if not (gf and gb):
            continue
        if r["op"] == "sgemm" and r["shape"] == "2048x2048x2048":
            pts.append(("cuBLAS" if r["algo"] == "cublas" else r["algo"], gf / gb, gf,
                        GRAY if r["algo"] == "cublas" else BLUE))
        if r["op"] == "attention" and r["algo"] == "flash" and r["shape"] == "32x512x64":
            pts.append(("flash attn", gf / gb, gf, AQUA))
    return pts, "minimum possible traffic"


# --------------------------------------------------------------------------- charts
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def charts(bench: list[dict], tb: list[dict], dev: dict, ncu_rows: list[dict]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})

    # 1. GEMM GFLOP/s at the largest size.
    g = [r for r in bench if r["op"] == "sgemm"]
    if g:
        n = max(int(r["shape"].split("x")[0]) for r in g)
        shape = f"{n}x{n}x{n}"
        by = {r["algo"]: fnum(r["gflops"]) for r in g if r["shape"] == shape}
        labels = [a for a in GEMM_ORDER if a in by] + (["cuBLAS"] if "cublas" in by else [])
        vals = [by[a] for a in GEMM_ORDER if a in by] + ([by["cublas"]] if "cublas" in by else [])
        colors = [BLUE] * (len(labels) - (1 if "cuBLAS" in labels else 0)) + ([GRAY] if "cuBLAS" in labels else [])
        fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
        y = list(range(len(labels)))[::-1]
        ax.barh(y, vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f"  {v:,.0f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(y, labels)
        ax.set_xlabel("GFLOP/s (higher is better)")
        ax.set_title(f"FP32 GEMM, M = N = K = {n}" + (f" on {dev['name']}" if dev.get("name") else ""))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(vals) * 1.18)
        _style(ax)
        fig.tight_layout()
        fig.savefig(RES / "gemm_gflops.png")
        plt.close(fig)
        made.append("gemm_gflops.png")

    # 2. Memory-bound kernels: GB/s at the first shape vs measured copy bandwidth.
    bw = next((fnum(r["gbps"]) for r in bench if r["op"] == "bandwidth" and r["algo"] == "copy_kernel"), None)
    panels = [(op, order) for op, order in [("softmax", SOFTMAX_ORDER), ("layernorm", LN_ORDER)]
              if any(r["op"] == op for r in bench)]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 3.0), dpi=150, sharex=True, squeeze=False)
        top = 0.0
        for ax, (op, order) in zip(axes[0], panels):
            rows = [r for r in bench if r["op"] == op]
            shape = rows[0]["shape"]
            by = {r["algo"]: fnum(r["gbps"]) for r in rows if r["shape"] == shape}
            labels = [a for a in order if a in by]
            vals = [by[a] for a in labels]
            top = max(top, max(vals), bw or 0)
            y = list(range(len(labels)))[::-1]
            ax.barh(y, vals, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
            for yi, v in zip(y, vals):
                # Long bars carry their value inside, so it never sits on the copy line.
                if bw and v > 0.6 * bw:
                    ax.text(v - bw * 0.03, yi, f"{v:,.0f}", va="center", ha="right", color="white", fontsize=9)
                else:
                    ax.text(v, yi, f"  {v:,.0f}", va="center", color=INK, fontsize=9)
            if bw:
                ax.axvline(bw, color=GRAY, linestyle="--", linewidth=1.5)
            ax.set_yticks(y, labels)
            ax.set_title(f"{op} {shape}")
            ax.set_xlabel(f"GB/s (dashed: copy, {bw:,.0f})" if bw else "GB/s")
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            _style(ax)
        for ax in axes[0]:
            ax.set_xlim(0, top * 1.22)
        fig.tight_layout()
        fig.savefig(RES / "bandwidth.png")
        plt.close(fig)
        made.append("bandwidth.png")

    # 3. Attention: time vs sequence length (non-causal), ours vs PyTorch SDPA.
    a = [r for r in tb if r["op"] == "attention" and "causal" not in r["shape"]]
    if a:
        series = [("ctk.naive", "naive (ours)", ORANGE), ("ctk.flash", "flash (ours)", BLUE),
                  ("F.sdpa", "PyTorch SDPA", GRAY)]
        fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
        for impl, label, color in series:
            pts = sorted((int(r["shape"].split("x")[1]), fnum(r["ms"])) for r in a if r["impl"] == impl)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, label=label)
            ax.text(xs[-1], ys[-1], f"  {label}", color=INK, fontsize=9, va="center")
        ax.set_yscale("log")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({int(r["shape"].split("x")[1]) for r in a}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("sequence length N (batch 4 x 8 heads, head dim 64)")
        ax.set_ylabel("ms (log scale, lower is better)")
        ax.set_title("Attention forward, FP32")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 * 1.9)
        _style(ax)
        fig.tight_layout()
        fig.savefig(RES / "attention.png")
        plt.close(fig)
        made.append("attention.png")

    # 4. Roofline. Uses DRAM bytes measured by Nsight Compute when available
    #    (true arithmetic intensity), otherwise the minimum possible traffic.
    peak = dev.get("peak_fp32_gflops")
    pts, basis = roofline_points(bench, ncu_rows)
    if peak and bw and pts:
        import numpy as np
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        lo = min(p[1] for p in pts) / 10
        hi = max(max(p[1] for p in pts) * 10, peak / bw * 10)
        xs = np.logspace(np.log10(lo), np.log10(hi), 200)
        ax.plot(xs, np.minimum(peak, xs * bw), color=INK2, linewidth=1.5)
        ax.text(xs[-1], peak, f"\nFP32 peak {peak:,.0f} GFLOP/s ", ha="right", va="top", color=INK2, fontsize=8)
        ax.text(xs[2], xs[2] * bw * 1.3, f"{bw:,.0f} GB/s (measured copy)", color=INK2, fontsize=8)
        placed = []
        for label, ai, gf, color in sorted(pts, key=lambda p: -p[2]):
            ax.scatter([ai], [gf], s=48, color=color, edgecolor="white", linewidth=2, zorder=3)
            # A point close to one already labelled gets its label on the left, so the two do not overlap.
            near = any(abs(np.log10(ai / a)) < 0.2 and abs(np.log10(gf / g)) < 0.15 for a, g in placed)
            ax.annotate(label, (ai, gf), textcoords="offset points", xytext=(-6, -3) if near else (6, -3),
                        ha="right" if near else "left", fontsize=8, color=INK)
            placed.append((ai, gf))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"arithmetic intensity (FLOP per DRAM byte, {basis})")
        ax.set_ylabel("GFLOP/s")
        ax.set_title("FP32 roofline" + (f": {dev['name']}" if dev.get("name") else ""))
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        _style(ax)
        fig.tight_layout()
        fig.savefig(RES / "roofline.png")
        plt.close(fig)
        made.append("roofline.png")
    return made


def charts_block(made: list[str]) -> str:
    if not made:
        return "_Charts appear here after a run._"
    titles = {"gemm_gflops.png": "FP32 GEMM throughput", "bandwidth.png": "Softmax and LayerNorm bandwidth",
              "attention.png": "Attention time vs sequence length", "roofline.png": "Roofline"}
    return "\n\n".join(f"![{titles.get(m, m)}](results/{m})" for m in made)


def tests_block() -> str:
    p = RES / "pytest.txt"
    if not p.exists():
        return "_Not run yet._"
    lines = [l for l in p.read_text().splitlines() if re.search(r"\b(passed|failed|error)", l)]
    return f"`pytest tests/test_kernels.py`: {lines[-1].strip('= ')}" if lines else "_No summary found._"


# --------------------------------------------------------------------------- README
def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- RESULTS:{name} -->)(.*?)(<!-- /RESULTS:{name} -->)", re.S)
    if not pat.search(text):
        print(f"warning: no RESULTS:{name} block in README")
        return text
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def main() -> None:
    dev = json.loads((RES / "device.json").read_text()) if (RES / "device.json").exists() else {}
    bench = read_csv(RES / "bench.csv")
    tb = read_csv(RES / "torch_bench.csv")
    ncu_status, ncu_rows = load_ncu()
    made = charts(bench, tb, dev, ncu_rows)
    text = README.read_text()
    for name, body in [
        ("device", device_block(dev, bench)),
        ("tests", tests_block()),
        ("gemm", gemm_block(bench)),
        ("hgemm", hgemm_block(bench)),
        ("softmax", membound_block(bench, "softmax", SOFTMAX_ORDER)),
        ("layernorm", membound_block(bench, "layernorm", LN_ORDER)),
        ("attention", attention_block(bench)),
        ("torch", torch_block(tb)),
        ("ncu", ncu_block(ncu_status, ncu_rows)),
        ("charts", charts_block(made)),
    ]:
        text = replace_block(text, name, body)
    README.write_text(text)
    print("README updated; charts:", ", ".join(made) or "none")


if __name__ == "__main__":
    main()
