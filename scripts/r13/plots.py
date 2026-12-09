"""Three-way comparison charts (plan 57): base, the finetuned LoRA adapter (R8's best) and the finetune served as FP8 + MTP.
Public wording only (user, 2026-12-08): no round names, "evaluation set" for the 300 dev questions.

Usage: python scripts/r13/plots.py [compare_dir] [out_dir]   (needs the `report` extra, like scripts/r10/plots.py)
Inputs, nothing typed by hand: data/eval/v3/r13_compare/metrics.json (`python -m pokesage.eval r10 --serve fp8mtp`),
the speed benchmarks in data/eval/v3/r12/metrics.json and data/eval/v3/r13/metrics.json, and each server's memory
lines in the box's vllm.log (data/eval/v3/r1{2,3}/box/logs/). Also prints the memory table for benchmark_results.md.
Colours as in R10/R12 (dataviz validator: all checks pass on white; amber below 3:1 contrast, so every bar is labelled):
base teal, adapter coral, FP8 + MTP violet, BF16 + MTP amber (memory chart only).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from pokesage.eval.r12 import r13_memory  # noqa: E402

CMP = Path(sys.argv[1] if len(sys.argv) > 1 else "data/eval/v3/r13_compare")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/compare")
OUT.mkdir(parents=True, exist_ok=True)
C = json.loads((CMP / "metrics.json").read_text())["cells"]
SPEED = {**json.loads(Path("data/eval/v3/r12/metrics.json").read_text())["speed"],
         **json.loads(Path("data/eval/v3/r13/metrics.json").read_text())["speed"]}
INK, MUTED = "#1f2328", "#6b7280"
MODELS = [("base", "Base Qwen3.5-9B", "#2a9d8f", "base"), ("ft-all325a16", "Finetuned (LoRA adapter)", "#e76f51", "lora"),
          ("ft-fp8mtp", "Finetuned, FP8 + MTP", "#6a4ce2", "fp8mtp")]   # (cell tag, label, colour, speed key)
NAME = {"s0": "S0 Closed-Book", "naive_rag": "S1 RAG", "s2a": "S2 ReAct Agent", "s2": "S3 Multi-Agent Graph"}
CELLS = [(s, t) for s in NAME for t in ("on", "off")]
plt.rcParams.update({   # the R10 chart style (scripts/r10/plots.py)
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlepad": 12, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#d0d4da", "axes.grid": True, "grid.color": "#eceef1", "axes.axisbelow": True,
    "figure.dpi": 160, "figure.facecolor": "white", "font.family": "DejaVu Sans"})


def cell(s, t, m):
    k = f"{s}|{t}|{m}"
    assert k in C, f"missing cell {k} in {CMP}/metrics.json"
    return C[k]


def grouped(ax, labels, vals, fmt, err=None, log=False):
    """One row per label, one bar per model (MODELS order, top to bottom), value printed at the bar end (or the
    whisker's end). vals[i][j] = label i, model j; err[i][j] = (low, high) or None."""
    h = 0.8 / len(MODELS)
    for j, (_, lab, col, _) in enumerate(MODELS):
        ys = [i + (j - (len(MODELS) - 1) / 2) * h for i in range(len(labels))]
        xs = [v[j] for v in vals]
        ax.barh(ys, xs, height=h * 0.9, color=col, edgecolor="white", linewidth=1.5, label=lab)
        if err:
            lo, hi = zip(*[e[j] for e in err])
            ax.errorbar(xs, ys, xerr=[[x - a for x, a in zip(xs, lo)], [b - x for x, b in zip(xs, hi)]], fmt="none",
                        ecolor=INK, elinewidth=1, capsize=2.5)
        for y, x, e in zip(ys, xs, [e[j][1] for e in err] if err else xs):
            ax.text(e, y, "  " + fmt(x), va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.margins(x=0.25)


def save(fig, name, title, subtitle):
    h = fig.get_figheight()   # title, subtitle and legend placed in inches from the top, so they never overlap
    fig.text(0.5, 1 - 0.15 / h, title, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.5, 1 - 0.6 / h, subtitle, ha="center", va="top", fontsize=11.5, color=MUTED)
    hs, ls = fig.axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.95 / h), ncol=len(ls), frameon=False, fontsize=12)
    fig.subplots_adjust(top=1 - 2.0 / h)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(OUT / name)


ROWS = [NAME[s] + f"\nthinking {t}" for s, t in CELLS]
pct = lambda v: f"{v:.1f}%"   # noqa: E731
secs = lambda v: f"{v:,.0f} s" if v >= 10 else f"{v:.1f} s"   # noqa: E731

# 1. Serving speed: one user at three context lengths, and 48 requests in flight
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"wspace": 0.45})
ctx = ["1k", "8k", "32k"]
grouped(a, [f"{c} tokens of context" for c in ctx], [[SPEED[k]["decode"][c] for *_, k in MODELS] for c in ctx],
        lambda v: f"{v:.0f}")
a.set_title("One user waiting", loc="left")
a.set_xlabel("generated tokens / s", color=MUTED)
grouped(b, ["48 requests at once"], [[SPEED[k]["burst48_gen_tok_s"] for *_, k in MODELS]], lambda v: f"{v:,.0f}")
b.set_title("A busy server", loc="left")
b.set_xlabel("generated tokens / s, all requests together", color=MUTED)
save(fig, "1_speed.png", "Serving speed on one L40S GPU (higher is better)",
     "Measured with the same benchmark for each server · FP8 + MTP is 1.9–2.5× the adapter for one user, 1.5× when busy")

# 2. Accuracy per system and thinking mode, with 95% intervals
fig, ax = plt.subplots(figsize=(12, 13))
grouped(ax, ROWS, [[100 * cell(s, t, m)["acc"] for m, *_ in MODELS] for s, t in CELLS], pct,
        err=[[tuple(100 * x for x in cell(s, t, m)["ci"]) for m, *_ in MODELS] for s, t in CELLS])
ax.set_xlabel("% fully correct · whisker = 95% interval", color=MUTED)
ax.set_xlim(0, 112)
save(fig, "2_accuracy.png", "Accuracy on the evaluation set (higher is better)",
     "FP8 + MTP stays within noise of the adapter everywhere except S2 with thinking on (−5.0 points)")

# 3. Tokens: median output per question and output per correct answer
fig, (a, b) = plt.subplots(1, 2, figsize=(17, 12), gridspec_kw={"wspace": 0.08}, sharey=True)
for ax, key, title in ((a, "out_median", "Median output tokens per question"),
                       (b, "out_per_correct", "Output tokens per correct answer")):
    grouped(ax, ROWS, [[cell(s, t, m)[key] for m, *_ in MODELS] for s, t in CELLS], lambda v: f"{v:,.0f}", log=True)
    ax.set_title(title, loc="left")
    ax.set_xlabel("tokens (reasoning + reply) · log scale", color=MUTED)
b.invert_yaxis()   # shared y: the second grouped() flipped it back
save(fig, "3_tokens.png", "Tokens spent (lower is better)",
     "Both finetuned servers think far less than base; FP8 + MTP spends about what the adapter does")

# 4. Time to answer for one user, from each question's tokens and each server's measured speed
fig, ax = plt.subplots(figsize=(12, 13))
grouped(ax, ROWS, [[cell(s, t, m)["lat1_meas_p50"] for m, *_ in MODELS] for s, t in CELLS], secs, log=True)
ax.set_xlabel("median seconds to the full answer · log scale", color=MUTED)
save(fig, "4_time_to_answer.png", "How long one user waits (lower is better)",
     "Median over the evaluation set · from each question's tokens and each server's measured speed, one user, idle L40S · "
     "FP8 + MTP answers about twice as fast as the adapter")


# 5. GPU memory: weights and the KV cache vLLM sizes from what is left (gpu-memory-utilization 0.90 of 48 GB)
V = r13_memory()
SERVERS = [("Base Qwen3.5-9B", "base", "#2a9d8f"), ("Finetuned (LoRA adapter)", "lora", "#e76f51"),
           ("Finetuned, BF16 + MTP", "bf16mtp", "#d28e05"), ("Finetuned, FP8 + MTP", "fp8mtp", "#6a4ce2")]
print("| server | weights GiB | KV cache GiB | KV cache tokens |")
for lab, k, _ in SERVERS:
    print(f"| {lab} | {V[k]['weights']:.2f} | {V[k]['kv']:.2f} | {V[k]['tokens']:,.0f} |")
fig, (a, b) = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"wspace": 0.5})
for i, (lab, k, col) in enumerate(SERVERS):
    a.barh(i, V[k]["weights"], color=col, edgecolor="white", linewidth=1.5, height=0.62, label=lab)
    a.barh(i, V[k]["kv"], left=V[k]["weights"], color=col, alpha=0.35, edgecolor="white", linewidth=1.5, height=0.62)
    a.text(V[k]["weights"] / 2, i, f"{V[k]['weights']:.1f}", ha="center", va="center", color="white", fontweight="bold")
    a.text(V[k]["weights"] + V[k]["kv"] / 2, i, f"{V[k]['kv']:.1f}", ha="center", va="center", color=INK)
    b.barh(i, V[k]["tokens"] / 1000, color=col, edgecolor="white", linewidth=1.5, height=0.62)
    b.text(V[k]["tokens"] / 1000, i, f"  {V[k]['tokens'] / 1000:,.0f}k", va="center", fontsize=10.5, color=INK)
for ax in (a, b):
    ax.set_yticks(range(len(SERVERS)), [s[0] for s in SERVERS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
a.set_title("GPU memory: weights (solid) + KV cache (light)", loc="left")
a.set_xlabel("GiB", color=MUTED)
b.set_title("KV cache: tokens the server can hold at once", loc="left")
b.set_xlabel("thousand tokens", color=MUTED)
b.margins(x=0.2)
save(fig, "5_gpu_memory.png", "GPU memory per server (L40S, 90% of 48 GB given to vLLM)",
     "FP8 cuts the weights by 39%, so the KV cache holds 30% more tokens than on the BF16 + MTP server")
