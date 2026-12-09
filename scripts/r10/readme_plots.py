"""README charts (14 PNGs, 220 DPI): plain-English titles, no statistics jargon.
Charts 1-4 read data/eval/v3/r10/metrics.json (base vs finetuned); 5-10 read data/eval/v3/r13_compare/metrics.json and the
speed benchmarks in data/eval/v3/r1{2,3}/metrics.json (base vs finetuned adapter vs finetuned served as FP8 + MTP, violet).
Charts 11-14 also read data/eval/v3/r12/metrics.json (S3 node-thinking and base thinking-cap cells) and each server's
memory from the box vLLM logs (pokesage.eval.r12.r13_memory).

Usage: python scripts/r10/readme_plots.py [r10_dir] [out_dir]   (needs the `report` extra: pip install -e ".[report]")
The audit-grade charts with CIs and every checkpoint stay in scripts/r10/plots.py -> docs/figures/r10/.
Colours: base teal #2a9d8f, finetuned coral #e76f51 (dataviz validator: all checks pass on white). S3 node segments use
categorical slots blue/yellow/magenta + grey (validator passes; contrast WARN -> every segment carries a direct label).
Every plotted number is read from metrics.json and printed to stdout, so the README packet can quote the same values.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from pokesage.eval.r12 import r13_memory  # noqa: E402

R10 = Path(sys.argv[1] if len(sys.argv) > 1 else "data/eval/v3/r10")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/readme")
OUT.mkdir(parents=True, exist_ok=True)
C = json.loads((R10 / "metrics.json").read_text())["cells"]
FT = "ft-all325a16"
BASE_C, FT_C, BASE_LIGHT, INK, MUTED, GRID = "#2a9d8f", "#e76f51", "#9fd3cc", "#1f2328", "#5b6470", "#eceef1"
SYS = ["s0", "naive_rag", "s2a", "s2"]
NAME = {"s0": "S0 Closed-Book", "naive_rag": "S1 RAG", "s2a": "S2 ReAct Agent", "s2": "S3 Multi-Agent Graph"}
SHORT = {"s0": "S0\nClosed-Book", "naive_rag": "S1\nRAG", "s2a": "S2\nReAct Agent", "s2": "S3\nMulti-Agent Graph"}
COMMA = FuncFormatter(lambda v, _: f"{v:,.0f}")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlepad": 14,
    "axes.labelsize": 14, "axes.labelcolor": MUTED, "xtick.labelsize": 13, "ytick.labelsize": 14, "xtick.color": MUTED,
    "ytick.color": INK, "axes.edgecolor": "#d0d4da", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white"})
LOG = []   # (figure, label, value) rows printed at the end for the README packet


def cell(s, t, m):
    k = f"{s}|{t}|{m}"
    assert k in C, f"missing cell {k} in metrics.json"
    return C[k]


def log(fig, label, value):
    LOG.append((fig, label, value))
    return value


def header(fig, title, subtitle):
    fig.text(0.02, 0.97, title, ha="left", va="top", fontsize=23, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=15, color=MUTED)


def legend(fig, y=0.86):
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASE_C, FT_C)]
    fig.legend(hs, ["Base", "Finetuned"], loc="upper left", bbox_to_anchor=(0.015, y),
               ncol=2, frameon=False, fontsize=15, handlelength=1.4, columnspacing=2.0)


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, facecolor="white")
    plt.close(fig)
    print(OUT / name)


def clean_y(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# 1. Part 1 hero: the base model's accuracy ladder and what each step costs (thinking on)
tags = {"s0": "Memory only", "naive_rag": "+ Wiki search", "s2a": "+ 16 tools", "s2": "+ Team of agents"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7.4))
fig.subplots_adjust(left=0.04, right=0.98, top=0.76, bottom=0.17, wspace=0.18)
header(fig, "Better architecture, better answers: but the best one costs the most",
       "Base Qwen3.5-9B with thinking on, the same evaluation questions for every system")
x = range(len(SYS))
acc = [log(1, f"{NAME[s]} accuracy %", round(100 * cell(s, "on", "base")["acc"], 1)) for s in SYS]
tok = [log(1, f"{NAME[s]} median output tokens", cell(s, "on", "base")["out_median"]) for s in SYS]
usd = [log(1, f"{NAME[s]} est. GPU $/1k q", round(cell(s, "on", "base")["est_usd_per_1k"], 2)) for s in SYS]
a1.bar(x, acc, width=0.62, color=BASE_C)
for i, v in enumerate(acc):
    a1.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=20, fontweight="bold", color=INK)
a1.set_ylim(0, 100)
a1.set_yticks([])
a1.spines["left"].set_visible(False)
a1.set_title("Questions answered correctly", loc="left")
a2.bar(x, tok, width=0.62, color=[BASE_LIGHT] * 3 + [BASE_C])
for i, (v, d) in enumerate(zip(tok, usd)):
    a2.text(i, v + 250, f"{v / 1000:.1f}k", ha="center", va="bottom", fontsize=20, fontweight="bold", color=INK)
    a2.text(i, v + 1300, f"${d:.2f} per 1k q", ha="center", va="bottom", fontsize=12.5, color=MUTED)
a2.set_ylim(0, max(tok) * 1.28)
a2.set_yticks([])
a2.spines["left"].set_visible(False)
a2.set_title("What it costs: output tokens per question", loc="left")
for ax in (a1, a2):
    ax.set_xticks(list(x), [SHORT[s] for s in SYS], fontsize=13.5, color=INK)
    ax.tick_params(axis="x", length=0, pad=8)
for i, s in enumerate(SYS):
    a1.text(i, -19, tags[s], ha="center", va="top", fontsize=13, style="italic", color=MUTED, transform=a1.transData)
fig.text(0.98, 0.03, "GPU $ is an estimate from the serving box's own throughput (rented L40S)", ha="right", fontsize=11.5,
         color=MUTED)
save(fig, "1_part1_base_ladder.png")

# 2. Part 2 hero: accuracy vs estimated GPU cost, base -> finetuned arrows (thinking on)
fig, ax = plt.subplots(figsize=(13, 8.6))
fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.11)
header(fig, "Fine-tuning made every system cheaper, and none of them worse",
       "Qwen3.5-9B before and after fine-tuning, thinking on. Each arrow is one system; up and left is better.")
legend(fig)
pts = {}
for s in SYS:
    b, f = cell(s, "on", "base"), cell(s, "on", FT)
    pts[s] = (b["est_usd_per_1k"], 100 * b["acc"], f["est_usd_per_1k"], 100 * f["acc"])
    for m, c in (("base", b), ("finetuned", f)):
        log(2, f"{NAME[s]} {m}: est $/1k, accuracy %", (round(c["est_usd_per_1k"], 2), round(100 * c["acc"], 1)))
    bx, by, fx, fy = pts[s]
    ax.annotate("", (fx, fy), (bx, by), arrowprops={"arrowstyle": "-|>,head_width=0.45,head_length=0.9",
                                                    "color": "#9aa1ab", "lw": 2.2, "shrinkA": 12, "shrinkB": 12})
    ax.scatter([bx], [by], s=260, color=BASE_C, edgecolor="white", linewidth=2.5, zorder=3)
    ax.scatter([fx], [fy], s=260, color=FT_C, edgecolor="white", linewidth=2.5, zorder=3)
# system labels sit beside each pair; offsets (points) chosen so no label meets an arrow or another label
label_at = {"s0": ((pts["s0"][0] + pts["s0"][2]) / 2, pts["s0"][1], (0, 18), "center"),
            "naive_rag": (pts["naive_rag"][0], pts["naive_rag"][1], (18, -12), "left"),
            "s2a": (pts["s2a"][0], pts["s2a"][1], (18, 10), "left"),
            "s2": (pts["s2"][0], pts["s2"][1], (0, 18), "center")}
for s, (lx, ly, off, ha) in label_at.items():
    ax.annotate(NAME[s], (lx, ly), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=15,
                fontweight="bold", color=INK)
for s, (bx, by, fx, fy) in pts.items():
    ax.annotate(f"{by:.0f}%  ${bx:.2f}", (bx, by), xytext=(0, -24), textcoords="offset points", ha="center",
                fontsize=12, color=BASE_C, fontweight="bold") if s in ("s0", "s2") else None
    ax.annotate(f"{fy:.0f}%  ${fx:.2f}", (fx, fy), xytext=(-18, 0), textcoords="offset points", ha="right",
                va="center", fontsize=12, color="#c4553a", fontweight="bold") if s in ("naive_rag", "s2a") else None
    ax.annotate(f"{fy:.0f}%  ${fx:.2f}", (fx, fy), xytext=(0, -24) if s == "s0" else (-18, 0), textcoords="offset points",
                ha="center" if s == "s0" else "right", va="center", fontsize=12, color="#c4553a",
                fontweight="bold") if s in ("s0", "s2") else None
# S1/S2 base points sit close together: their values go on the line under each system name
for s, dy in (("naive_rag", -36), ("s2a", -14)):
    ax.annotate(f"base {pts[s][1]:.0f}%  ${pts[s][0]:.2f}", (pts[s][0], pts[s][1]), xytext=(18, dy),
                textcoords="offset points", ha="left", va="center", fontsize=12, color=BASE_C, fontweight="bold")
# the headline comparison: finetuned S2 vs base S3
f2, b3 = pts["s2a"], pts["s2"]
ax.annotate(f"Finetuned S2 ({f2[3]:.0f}%) almost matches Base S3 ({b3[1]:.0f}%)\n"
            f"at about {b3[0] / f2[2]:.0f}× lower cost", (f2[2], f2[3]), xytext=(0.5, 98), textcoords="data",
            fontsize=14.5, color=INK, ha="left", va="center",
            bbox={"boxstyle": "round,pad=0.5", "fc": "#fff4ef", "ec": FT_C, "lw": 1.2},
            arrowprops={"arrowstyle": "-", "color": FT_C, "lw": 1.2, "connectionstyle": "arc3,rad=0.15"})
ax.set_xlim(-0.15, 3.0)
ax.set_ylim(0, 106)
ax.set_xlabel("Estimated GPU cost per 1,000 questions (US $)", labelpad=10)
ax.set_ylabel("Questions answered correctly (%)", labelpad=10)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.2f}" if v else "$0"))
ax.grid(True, axis="both")
save(fig, "2_part2_pareto_hero.png")

# 3. Part 2: shorter thinking on every system + where S3's savings came from (thinking on)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.8), gridspec_kw={"width_ratios": [1.05, 1]})
fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.12, wspace=0.42)
header(fig, "Fine-tuning cut the overthinking on every system",
       "Qwen3.5-9B before and after fine-tuning, thinking on. Same questions, same tools: it just reasons for far less.")
legend(fig)
y = list(range(len(SYS)))
for i, s in enumerate(SYS):
    b, f = cell(s, "on", "base")["out_median"], cell(s, "on", FT)["out_median"]
    k = log(3, f"{NAME[s]} median output tokens base -> finetuned, ×fewer", (b, f, round(b / f, 1)))[2]
    a1.barh(i - 0.19, b, height=0.36, color=BASE_C)
    a1.barh(i + 0.19, f, height=0.36, color=FT_C)
    a1.text(b + 150, i - 0.19, f"{b:,.0f}", va="center", fontsize=13, color=INK)
    a1.text(f + 150, i + 0.19, f"{f:,.0f}", va="center", fontsize=13, color=INK)
    a1.text(max(b, f) + 2300, i, f"{k:.0f}× fewer", va="center", ha="left", fontsize=15, fontweight="bold",
            color="white", bbox={"boxstyle": "round,pad=0.35", "fc": FT_C, "ec": "none"})
a1.set_yticks(y, [NAME[s].replace(" ", "\n", 1) for s in SYS])
a1.invert_yaxis()
a1.set_xlim(0, 17500)
a1.set_xticks(range(0, 16001, 4000))
a1.xaxis.set_major_formatter(COMMA)
a1.set_xlabel("median output tokens per question")
a1.set_title("Output tokens per question", loc="left")
a1.grid(True, axis="x")
clean_y(a1)
# S3 nodes, mean output tokens per question; planner + specialist agents folded into one segment
SEG = [("Router", ["router"], "#257de0"), ("Planner + specialists", ["planner", "data", "knowledge", "calc", "strategist"],
                                           "#c9ced6"),
       ("Composer", ["composer"], "#f2a600"), ("Critic", ["critic"], "#ee7fac")]


def s3_steps(ax, fig_no, rows, gap=1.0):
    """S3 output tokens by step, one stacked bar per (label, cell, colour). The first row's segments carry inside
    labels and the step names above; later rows are too narrow, so their values go on a line underneath."""
    for r, (name, c, colour) in enumerate(rows):
        row, n = r * gap, c["nodes_per_q"]
        assert set(n) <= {k for _, ks, _ in SEG for k in ks}, f"unplotted S3 node in {name}: {set(n)}"
        left, parts = 0, []
        for lab, ks, col in SEG:
            v = log(fig_no, f"S3 {name} mean output tokens: {lab}", round(sum(n.get(k, {}).get("out", 0) for k in ks)))
            ax.barh(row, v, left=left, height=0.58, color=col, edgecolor="white", linewidth=2)
            if r == 0:
                ax.text(left + v / 2, row, f"{v / 1000:.1f}k", ha="center", va="center", fontsize=13, fontweight="bold",
                        color=INK)
                ax.text(left + v / 2, -0.42, lab.replace(" + ", " +\n"), ha="center", va="bottom", fontsize=12, color=INK)
            else:
                parts.append(f"{lab} {v / 1000:.1f}k")
            left += v
        total = log(fig_no, f"S3 {name} mean output tokens: total", round(c["out_mean"]))
        assert abs(total - left) < 2, f"S3 {name}: node sum {left} != out_mean {total}"
        ax.text(left + 250, row, f"{total / 1000:.1f}k", va="center", fontsize=17, fontweight="bold", color=INK)
        if parts:
            ax.text(0, row + 0.4, " · ".join(parts[:2]) + "\n" + " · ".join(parts[2:]), ha="left", va="top",
                    fontsize=12.5, color=INK)
    ax.set_yticks([r * gap for r in range(len(rows))], [x[0] for x in rows])
    for t, (_, _, c) in zip(ax.get_yticklabels(), rows):
        t.set_color(c)
        t.set_fontweight("bold")
    ax.set_ylim((len(rows) - 1) * gap + 0.85, -0.95)


s3_steps(a2, 3, [("Base", cell("s2", "on", "base"), BASE_C), ("Finetuned", cell("s2", "on", FT), FT_C)])
a2.set_xlim(0, 15500)
a2.xaxis.set_major_formatter(COMMA)
a2.set_xlabel("mean output tokens per question")
a2.set_title("S3 Multi-Agent Graph, by step", loc="left")
a2.grid(True, axis="x")
clean_y(a2)
save(fig, "3_part2_efficiency_and_s3.png")

# 4. Part 2: S2 agent scorecard + S1 thinking-off "instant mode"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.4), gridspec_kw={"width_ratios": [1.15, 1]})
fig.subplots_adjust(left=0.2, right=0.97, top=0.74, bottom=0.08, wspace=0.62)
header(fig, "A more reliable agent, and RAG that no longer needs to think",
       "Qwen3.5-9B before and after fine-tuning. Left: S2 ReAct Agent, thinking on. Right: S1 RAG.")
legend(fig)
b, f = cell("s2a", "on", "base"), cell("s2a", "on", FT)
rows = [("Correct answers", "acc"), ("Valid JSON on the first try", "first_try_json"),
        ("Failed tool calls fixed\non the next call", "recovered_share"), ("Ran out of turns\n(lower is better)", "budget_hit")]
for i, (lab, k) in enumerate(rows):
    bv, fv = log(4, f"S2 {lab.replace(chr(10), ' ')} % base -> finetuned", (round(100 * b[k], 1), round(100 * f[k], 1)))
    a1.barh(i - 0.19, bv, height=0.36, color=BASE_C)
    a1.barh(i + 0.19, fv, height=0.36, color=FT_C)
    for v, dy in ((bv, -0.19), (fv, 0.19)):
        a1.text(v + 1.5, i + dy, f"{v:.0f}%" if v >= 10 else f"{v:.1f}%", va="center", fontsize=14, fontweight="bold",
                color=INK)
a1.set_yticks(range(len(rows)), [r[0] for r in rows])
a1.invert_yaxis()
a1.set_xlim(0, 112)
a1.set_xticks([])
a1.spines["bottom"].set_visible(False)
a1.set_title("S2 ReAct Agent scorecard", loc="left")
clean_y(a1)
bars = [("Base\nthinking off", cell("naive_rag", "off", "base"), BASE_LIGHT),
        ("Finetuned\nthinking off", cell("naive_rag", "off", FT), FT_C),
        ("Base\nthinking on", cell("naive_rag", "on", "base"), BASE_C)]
for i, (lab, c, col) in enumerate(bars):
    v, t = log(4, f"S1 {lab.replace(chr(10), ' ')}: accuracy %, median output tokens", (round(100 * c["acc"], 1),
                                                                                         c["out_median"]))
    a2.bar(i, v, width=0.62, color=col)
    a2.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=20, fontweight="bold", color=INK)
    a2.text(i, v / 2, f"{t:,.0f}\ntokens", ha="center", va="center", fontsize=13, color="white" if col != BASE_LIGHT
            else INK, fontweight="bold")
a2.set_xticks(range(3), [b_[0] for b_ in bars], fontsize=13.5, color=INK)
a2.tick_params(axis="x", length=0, pad=8)
a2.set_ylim(0, 92)
a2.set_yticks([])
a2.spines["left"].set_visible(False)
a2.set_title("S1 RAG: no thinking needed", loc="left")
save(fig, "4_part2_s2_and_fast_rag.png")


def hgroup(ax, labels, vals, cols, fmt, badge=None, step=None):
    """One row per label, one bar per series (top to bottom), value at the bar end. badge=(i, j, word): the ratio of
    series i and j as a "N× word" pill in series j's colour past the row's longest bar, like chart 3's "N× fewer"."""
    h = 0.8 / len(cols)
    top = max(max(v) for v in vals)
    for r, row in enumerate(vals):
        for j, (v, c) in enumerate(zip(row, cols)):
            y = r + (j - (len(cols) - 1) / 2) * h
            ax.barh(y, v, height=h * 0.92, color=c)
            ax.text(v + top * 0.012, y, fmt(v), va="center", fontsize=13, color=INK)
        if badge:
            i, j, word = badge
            k = max(row[i], row[j]) / min(row[i], row[j])
            ax.text(max(row) + top * 0.17, r, f"{k:.1f}× {word}" if k < 10 else f"{k:.0f}× {word}", va="center",
                    ha="left", fontsize=15, fontweight="bold", color="white",
                    bbox={"boxstyle": "round,pad=0.35", "fc": cols[j], "ec": "none"})
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * (1.55 if badge else 1.18))
    if step:
        ax.set_xticks(range(0, int(ax.get_xlim()[1]) + 1, step))
    ax.xaxis.set_major_formatter(COMMA)
    ax.grid(True, axis="x")
    clean_y(ax)


secs = lambda v: f"{v:,.0f} s" if v >= 10 else f"{v:.1f} s"   # noqa: E731
ROWS = [NAME[s].replace(" ", "\n", 1) for s in SYS]

# Charts 5-10 read the R13 comparison: base, the finetuned adapter and the finetune served as FP8 + MTP
CMP = json.loads(Path("data/eval/v3/r13_compare/metrics.json").read_text())["cells"]


def cmp(s, m):
    assert f"{s}|on|{m}" in CMP, f"missing cell {s}|on|{m} in r13_compare"
    return CMP[f"{s}|on|{m}"]


# 5. Time to answer, base vs finetuned (thinking on), from each server's measured speed (the same numbers as chart 6)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.8))
fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.12, wspace=0.42)
header(fig, "Fine-tuning made every system answer sooner",
       "Qwen3.5-9B before and after fine-tuning, thinking on. Median wait for one user over the evaluation set, "
       "idle L40S GPU.")
legend(fig)
for ax, key, title in ((a1, "lat1_meas_p50", "Full answer ready"), (a2, "ttfat1_meas_p50", "First word of the answer")):
    v = [log(5, f"{NAME[s]} {key} s base, finetuned", (round(cmp(s, "base")[key], 1),
                                                      round(cmp(s, FT)[key], 1))) for s in SYS]
    hgroup(ax, ROWS, v, (BASE_C, FT_C), secs, badge=(0, 1, "faster") if ax is a1 else None, step=100)
    ax.set_title(title, loc="left")
    ax.set_xlabel("median seconds (from measured server speed)")
a2.set_yticklabels([])
save(fig, "5_time_to_answer.png")

# 6 + 7: base vs finetuned adapter vs finetuned served as FP8 + MTP (the R13 comparison, measured server speeds)
SPEED = {**json.loads(Path("data/eval/v3/r12/metrics.json").read_text())["speed"],
         **json.loads(Path("data/eval/v3/r13/metrics.json").read_text())["speed"]}
FP8_C = "#6a4ce2"   # violet, as in scripts/r13/plots.py (validator passes)
M3 = [("base", "base", BASE_C, "Base"), ("ft-all325a16", "lora", FT_C, "Finetuned"),
      ("ft-fp8mtp", "fp8mtp", FP8_C, "Finetuned, FP8 + MTP")]   # (cell tag, speed key, colour, label)


def legend3(fig, y=0.86):
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for *_, c, _ in M3], [m[3] for m in M3], loc="upper left",
               bbox_to_anchor=(0.015, y), ncol=3, frameon=False, fontsize=15, handlelength=1.4, columnspacing=2.0)


# 6. Time to answer, thinking on, three servers
v = [log(6, f"{NAME[s]} lat1_meas_p50 s base, finetuned, fp8mtp",
         tuple(round(cmp(s, m)["lat1_meas_p50"], 1) for m, *_ in M3)) for s in SYS]
fig, ax = plt.subplots(figsize=(13, 8.8))
fig.subplots_adjust(left=0.17, right=0.97, top=0.76, bottom=0.1)
header(fig, f"Fine-tuning plus a faster server: answers up to {max(r[0] / r[2] for r in v):.0f}× sooner",
       "Qwen3.5-9B, thinking on. Median wait for one user over the evaluation set, from each server's measured speed\n"
       "on an idle L40S GPU. Badges compare Finetuned, FP8 + MTP with Base.")
legend3(fig, y=0.85)
hgroup(ax, ROWS, v, [m[2] for m in M3], secs, badge=(0, 2, "faster"), step=50)
ax.set_xlabel("median seconds to the full answer")
save(fig, "6_time_to_answer_fp8mtp.png")

# 7. Serving speed: one user at three context lengths, and 48 requests at once
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.4), gridspec_kw={"width_ratios": [1.3, 1]})
fig.subplots_adjust(left=0.13, right=0.95, top=0.72, bottom=0.12, wspace=0.42)
header(fig, "A faster way to serve the finetuned model: about twice the speed",
       "Qwen3.5-9B on one L40S GPU, same benchmark for each server (higher is better). "
       "Badges compare Finetuned, FP8 + MTP with Base.")
legend3(fig)
ctx = ["1k", "8k", "32k"]
v = [log(7, f"{c} context tok/s", tuple(SPEED[k]["decode"][c] for _, k, *_ in M3)) for c in ctx]
hgroup(a1, [f"{c} tokens\nof context" for c in ctx], v, [m[2] for m in M3], lambda x: f"{x:.0f}",
       badge=(0, 2, "faster"), step=25)
a1.set_title("One user waiting", loc="left")
a1.set_xlabel("generated tokens per second")
v = [log(7, "48 requests tok/s", tuple(SPEED[k]["burst48_gen_tok_s"] for _, k, *_ in M3))]
hgroup(a2, ["48 requests\nat once"], v, [m[2] for m in M3], lambda x: f"{x:,.0f}", badge=(0, 2, "faster"), step=400)
a2.set_title("A busy server", loc="left")
a2.set_xlabel("generated tokens per second, all requests")
save(fig, "7_speed_fp8mtp.png")

# 8. Cost vs accuracy, one panel per system: base -> finetuned (adapter) and finetuned FP8 + MTP (thinking on)
USD = FuncFormatter(lambda v, _: f"${v:.2f}")
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.08, wspace=0.22, hspace=0.42)
header(fig, "Fine-tuning cut the cost on every system; FP8 + MTP keeps it there",
       "Qwen3.5-9B, thinking on, the same evaluation questions. Up and left is better. "
       "GPU $ is an estimate from each server's own throughput.")
legend3(fig, y=0.885)
OFF = {"base": ((10, 10), "left"), "ft-all325a16": ((-12, 12), "right"), "ft-fp8mtp": ((-12, -30), "right")}
for ax, s in zip(axs.flat, SYS):
    p = {m: (cmp(s, m)["est_usd_per_1k"], 100 * cmp(s, m)["acc"]) for m, *_ in M3}
    for m, *_ in M3:
        log(8, f"{NAME[s]} {m}: est $/1k, accuracy %", tuple(round(x, 2) for x in p[m]))
    for m in ("ft-all325a16", "ft-fp8mtp"):
        ax.annotate("", p[m], p["base"], arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.7",
                                                     "color": "#9aa1ab", "lw": 1.8, "shrinkA": 10, "shrinkB": 10})
    for m, _, col, lab in M3:
        x, y = p[m]
        ax.scatter([x], [y], s=200 if m == "ft-all325a16" else 140, color=col, edgecolor="white", linewidth=2, zorder=3)
        off, ha = OFF[m]
        if s == "s0" and m != "base":   # S0's finetuned points sit at the y axis: labels go right instead
            off, ha = (12, off[1]), "left"
        ax.annotate(f"{y:.0f}%  ${x:.2f}", (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=12.5,
                    fontweight="bold", color=col)
    xs, ys = [v[0] for v in p.values()], [v[1] for v in p.values()]
    ax.set_xlim(0, max(xs) * 1.3)
    ax.set_ylim(max(0, min(ys) - 12), min(100, max(ys) + 12))
    ax.xaxis.set_major_formatter(USD)
    ax.grid(True, axis="both")
    ax.set_title(NAME[s], loc="left")
for ax in axs[1]:
    ax.set_xlabel("Estimated GPU cost per 1,000 questions")
for ax in axs[:, 0]:
    ax.set_ylabel("Correct (%)")
save(fig, "8_cost_vs_accuracy_fp8mtp.png")

# 9. Chart 1 with all three models: accuracy and output tokens (with est. GPU $) per system, thinking on
fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 7.6))
fig.subplots_adjust(left=0.03, right=0.98, top=0.72, bottom=0.17, wspace=0.12)
header(fig, "Fine-tuning keeps the accuracy and cuts what each answer costs",
       "Qwen3.5-9B with thinking on, the same evaluation questions for every system")
legend3(fig)
w = 0.27
for j, (m, _, col, lab) in enumerate(M3):
    xs = [i + (j - 1) * w for i in range(len(SYS))]
    acc = [log(9, f"{NAME[s]} {m} accuracy %", round(100 * cmp(s, m)["acc"], 1)) for s in SYS]
    tok = [log(9, f"{NAME[s]} {m} median output tokens", cmp(s, m)["out_median"]) for s in SYS]
    usd = [log(9, f"{NAME[s]} {m} est. GPU $/1k q", round(cmp(s, m)["est_usd_per_1k"], 2)) for s in SYS]
    a1.bar(xs, acc, width=w * 0.92, color=col)
    a2.bar(xs, tok, width=w * 0.92, color=col)
    for x, v in zip(xs, acc):
        a1.text(x, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
    for x, v, d in zip(xs, tok, usd):
        a2.text(x, v + 200, f"{v / 1000:.1f}k", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=INK)
        a2.text(x, v + 1000, f"${d:.2f}", ha="center", va="bottom", fontsize=11, color=MUTED)
a1.set_ylim(0, 100)
a2.set_ylim(0, 13600)
a1.set_title("Questions answered correctly", loc="left")
a2.set_title("What it costs: output tokens (and GPU $ per 1k questions)", loc="left")
for ax in (a1, a2):
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(len(SYS)), [SHORT[s] for s in SYS], fontsize=13.5, color=INK)
    ax.tick_params(axis="x", length=0, pad=8)
fig.text(0.98, 0.03, "GPU $ is an estimate from each server's own throughput (rented L40S)", ha="right", fontsize=11.5,
         color=MUTED)
save(fig, "9_accuracy_and_cost_fp8mtp.png")

# 10. Chart 3 with all three models: output tokens per system, and S3 by step
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 8.6), gridspec_kw={"width_ratios": [1.05, 1]})
fig.subplots_adjust(left=0.13, right=0.97, top=0.75, bottom=0.11, wspace=0.5)
header(fig, "Fine-tuning cut the overthinking on every system, on both servers",
       "Qwen3.5-9B, thinking on. Same questions, same tools: it just reasons for far less. "
       "Badges compare Finetuned, FP8 + MTP with Base.")
legend3(fig)
v = [log(10, f"{NAME[s]} median output tokens base, finetuned, fp8mtp",
         tuple(cmp(s, m)["out_median"] for m, *_ in M3)) for s in SYS]
hgroup(a1, ROWS, v, [m[2] for m in M3], lambda x: f"{x:,.0f}", badge=(0, 2, "fewer"), step=4000)
a1.set_xlabel("median output tokens per question")
a1.set_title("Output tokens per question", loc="left")
s3_steps(a2, 10, [(lab, cmp("s2", m), col) for m, _, col, lab in M3], gap=1.35)
a2.set_yticklabels(["Base", "Finetuned", "Finetuned,\nFP8 + MTP"])
for t, (_, _, c, _) in zip(a2.get_yticklabels(), M3):
    t.set_color(c)
    t.set_fontweight("bold")
a2.set_xlim(0, 15500)
a2.xaxis.set_major_formatter(COMMA)
a2.set_xlabel("mean output tokens per question")
a2.set_title("S3 Multi-Agent Graph, by step", loc="left")
a2.grid(True, axis="x")
clean_y(a2)
save(fig, "10_tokens_fp8mtp.png")

# 11-14: the engineering story, from the R12/R13 serving experiments (no new runs)
R12C = json.loads(Path("data/eval/v3/r12/metrics.json").read_text())["cells"]
AMBER, BLUE, GREY = "#d28e05", "#257de0", "#c9ced6"   # BF16 + MTP as in scripts/r13/plots.py; blue/grey as chart 3


def r12cell(k):
    assert k in R12C, f"missing cell {k} in data/eval/v3/r12/metrics.json"
    return R12C[k]


def hbars(ax, rows, fmt, note=None):
    """One bar per (label, value, colour), top to bottom, value at the bar end; note(i) adds muted text after it."""
    top = max(v for _, v, _ in rows)
    for i, (_, v, c) in enumerate(rows):
        ax.barh(i, v, height=0.62, color=c)
        ax.text(v + top * 0.015, i, fmt(v), va="center", fontsize=14, fontweight="bold", color=INK)
        if note and note(i):
            ax.text(v + top * 0.015, i + 0.27, note(i), va="top", fontsize=12, color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    clean_y(ax)


# 11. S3 Multi-Agent Graph, one user, every layer stacked: finetune -> FP8 + MTP serving -> thinking off on 3 of 4 roles
steps = [("Base", cmp("s2", "base"), BASE_C), ("+ Fine-tuning\n(LoRA adapter)", cmp("s2", FT), FT_C),
         ("+ Merge, FP8 + MTP\nserving", cmp("s2", "ft-fp8mtp"), FP8_C)]
assert "s2|on-rpc|ft-fp8mtp" in CMP, "missing S3 on-rpc cell in r13_compare"
steps.append(("+ Thinking off on Router,\nPlanner and Critic", CMP["s2|on-rpc|ft-fp8mtp"], BLUE))
t0 = steps[0][1]["lat1_meas_p50"]
rows = [(lab, log(11, f"S3 {lab.replace(chr(10), ' ')}: s, accuracy %", (round(c["lat1_meas_p50"], 1),
                                                                        round(100 * c["acc"], 1)))[0], col)
        for lab, c, col in steps]
fig, ax = plt.subplots(figsize=(15, 7.6))
fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.1)
header(fig, f"S3 Multi-Agent Graph: from {t0:.0f} s to {rows[-1][1]:.0f} s per answer, same accuracy",
       "Qwen3.5-9B, thinking on, one user on an idle L40S GPU. Median wait over the evaluation set, from each "
       "server's measured speed.")
hbars(ax, rows, lambda v: f"{v:,.0f} s" if v >= 10 else f"{v:.1f} s",
      note=lambda i: f"{100 * steps[i][1]['acc']:.0f}% correct")
for i, (_, v, col) in enumerate(rows[1:], 1):
    ax.text(v + t0 * 0.12, i, f"{t0 / v:.1f}× faster", va="center", ha="left", fontsize=15, fontweight="bold",
            color="white", bbox={"boxstyle": "round,pad=0.35", "fc": col, "ec": "none"})
ax.set_xlim(0, t0 * 1.25)
bf16 = log(11, "S3 thinking off on Router/Planner/Critic, merged BF16 server: accuracy %",
           round(100 * r12cell("r12-nodes|s2|on-rpc|ft-merged")["acc"], 1))
fig.text(0.98, 0.03, f"Last step on the merged BF16 server instead: {bf16:.1f}% correct (within noise of "
         f"{100 * steps[-1][1]['acc']:.0f}%)", ha="right", fontsize=11.5, color=MUTED)
save(fig, "11_s3_end_to_end_journey.png")

# 12. GPU memory per server: weights + KV cache (left) and the KV cache's token capacity (right), from the vLLM logs
MEM = r13_memory()
SRV = [("Base", "base", BASE_C), ("Finetuned\n(LoRA adapter)", "lora", FT_C),
       ("Finetuned,\nBF16 + MTP", "bf16mtp", AMBER), ("Finetuned,\nFP8 + MTP", "fp8mtp", FP8_C)]
for lab, k, _ in SRV:
    log(12, f"{lab.replace(chr(10), ' ')}: weights GiB, KV GiB, KV tokens", tuple(MEM[k].values()))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.8))
fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.08, wspace=0.42)
w8 = 1 - MEM["fp8mtp"]["weights"] / MEM["bf16mtp"]["weights"]
kv8 = MEM["fp8mtp"]["tokens"] / MEM["bf16mtp"]["tokens"] - 1
header(fig, f"FP8 shrinks the weights {100 * w8:.0f}%, so the GPU holds {100 * kv8:.0f}% more conversation",
       "Qwen3.5-9B servers on one 48 GB L40S, 90% given to vLLM. MTP's extra layer costs KV cache; FP8 pays it back.")
for i, (_, k, col) in enumerate(SRV):
    wt, kv = MEM[k]["weights"], MEM[k]["kv"]
    a1.barh(i, wt, height=0.62, color=col)
    a1.barh(i, kv, left=wt, height=0.62, color=col, alpha=0.35)
    a1.text(wt / 2, i, f"{wt:.1f}", ha="center", va="center", fontsize=14, fontweight="bold", color="white")
    a1.text(wt + kv / 2, i, f"{kv:.1f}", ha="center", va="center", fontsize=14, color=INK)
a1.set_yticks(range(len(SRV)), [s[0] for s in SRV])
a1.invert_yaxis()
a1.set_xlabel("GiB: model weights (solid) + KV cache (light)")
a1.set_title("Where the GPU memory goes", loc="left")
a1.grid(True, axis="x")
clean_y(a1)
hbars(a2, [(lab, MEM[k]["tokens"] / 1000, col) for lab, k, col in SRV], lambda v: f"{v:,.0f}k")
a2.set_yticklabels([])
a2.text(MEM["fp8mtp"]["tokens"] / 1000 * 1.38, 3, f"+{100 * kv8:.0f}% vs BF16 + MTP", va="center", fontsize=15,
        fontweight="bold", color="white", bbox={"boxstyle": "round,pad=0.35", "fc": FP8_C, "ec": "none"})
a2.set_xlim(0, MEM["fp8mtp"]["tokens"] / 1000 * 2.4)
a2.set_title("Tokens the KV cache can hold at once", loc="left")
save(fig, "12_vram_and_kv_capacity.png")

# 13. One-user decode speed at 1k context, every serving variant measured on the box, slowest first
LAD = [("Finetuned, LoRA adapter", "lora", FT_C), ("Base", "base", BASE_C), ("Finetuned, merged (BF16)", "merged", GREY),
       ("Merged + FP8", "fp8", BLUE), ("Merged + MTP (BF16)", "merged-mtp", AMBER), ("Merged + FP8 + MTP", "fp8mtp", FP8_C)]
rows = [(lab, log(13, f"{lab} 1k decode tok/s", SPEED[k]["decode"]["1k"]), col) for lab, k, col in LAD]   # unrounded: 68.5 must show as 69
fig, ax = plt.subplots(figsize=(14, 7.2))
fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.06)
lo = rows[0][1]
header(fig, f"Each serving trick adds speed, and FP8 and MTP stack: {rows[-1][1] / lo:.1f}× the adapter",
       "Qwen3.5-9B on one L40S GPU: tokens per second one user sees at 1k tokens of context (higher is better).")
hbars(ax, rows, lambda v: f"{v:.0f} tok/s", note=lambda i: f"{rows[i][1] / lo:.1f}× the adapter" if i else None)
ax.set_xlim(0, rows[-1][1] * 1.2)
save(fig, "13_serving_decode_ladder.png")

# 14. Why fine-tune instead of capping thinking: S1 RAG, base vs base capped at the finetune's p90 thinking vs finetune
cap = r12cell("r12-cap|naive_rag|on-cap|base")
RAGS = [("Base", cell("naive_rag", "on", "base"), BASE_C), ("Base, thinking\ncapped", cap, BASE_LIGHT),
        ("Finetuned", cell("naive_rag", "on", FT), FT_C)]
for lab, c, _ in RAGS:
    log(14, f"S1 {lab.replace(chr(10), ' ')}: accuracy %, hallucination %, median output tokens",
        (round(100 * c["acc"], 1), round(100 * c["halluc"], 1), c["out_median"]))
fig, axs = plt.subplots(1, 3, figsize=(16, 6.6))
fig.subplots_adjust(left=0.03, right=0.98, top=0.72, bottom=0.14, wspace=0.18)
d = 100 * (RAGS[0][1]["acc"] - cap["acc"])
header(fig, "Capping base's thinking is not the same as fine-tuning",
       f"S1 RAG, Qwen3.5-9B, the evaluation set. Capped to the finetune's own (90th-percentile) thinking length, "
       f"base loses {d:.1f} points.")
for ax, key, title, fmt in ((axs[0], "acc", "Questions answered correctly", lambda v: f"{100 * v:.0f}%"),
                            (axs[1], "halluc", "Hallucinated answers (lower is better)", lambda v: f"{100 * v:.0f}%"),
                            (axs[2], "out_median", "Output tokens per question", lambda v: f"{v / 1000:.1f}k")):
    vs = [c[key] for _, c, _ in RAGS]
    ax.bar(range(3), vs, width=0.62, color=[c for *_, c in RAGS])
    for i, v in enumerate(vs):
        ax.text(i, v + max(vs) * 0.02, fmt(v), ha="center", va="bottom", fontsize=18, fontweight="bold", color=INK)
    ax.set_ylim(0, max(vs) * 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(3), [r[0] for r in RAGS], fontsize=13, color=INK)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_title(title, loc="left", fontsize=15)
save(fig, "14_learned_compression_control.png")

for fig_, lab, v in LOG:
    print(f"fig{fig_}\t{lab}\t{v}")
