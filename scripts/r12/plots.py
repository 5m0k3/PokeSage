"""R12 charts (plan 55): the inference experiments next to base and the finetuned adapter, from metrics.json only.

Usage: python scripts/r12/plots.py [r12_dir] [r10_dir] [out_dir]   (needs the `report` extra, like scripts/r10/plots.py)
Inputs: data/eval/v3/r12/metrics.json (`python -m pokesage.eval r12`) and data/eval/v3/r10/metrics.json (base and
finetuned thinking-on rows on dev 300, the references R12 is paired against).
Colours (dataviz validator, all checks pass on white; the yellow's contrast warning is met by printed values): base
teal #2a9d8f and finetuned coral #e76f51 as in R10; merged #257de0; + MTP #d28e05; FP8 #6a4ce2. Variants of a series
(base capped, base + MTP) reuse its colour with a hatch.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R12 = Path(sys.argv[1] if len(sys.argv) > 1 else "data/eval/v3/r12")
R10 = Path(sys.argv[2] if len(sys.argv) > 2 else "data/eval/v3/r10")
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "docs/figures/r12")
OUT.mkdir(parents=True, exist_ok=True)
M = json.loads((R12 / "metrics.json").read_text())
R = json.loads((R10 / "metrics.json").read_text())["cells"]
FT = "ft-all325a16"
INK, MUTED = "#1f2328", "#6b7280"
TEAL, CORAL, BLUE, YELLOW, VIOLET = "#2a9d8f", "#e76f51", "#257de0", "#d28e05", "#6a4ce2"
NAME = {"s0": "S0 Closed-Book", "naive_rag": "S1 RAG", "s2a": "S2 ReAct Agent", "s2": "S3 Multi-Agent Graph"}
plt.rcParams.update({   # the R10 chart style (scripts/r10/plots.py)
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlepad": 12, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#d0d4da", "axes.grid": True, "grid.color": "#eceef1", "axes.axisbelow": True,
    "figure.dpi": 160, "figure.facecolor": "white", "font.family": "DejaVu Sans", "hatch.color": "white"})


def get(d, k):
    assert k in d, f"missing {k} in metrics.json"
    return d[k]


def hbars(ax, rows, fmt, xlabel):
    """rows = [(label, value, colour, hatch)], top to bottom, value printed at the bar end."""
    y = range(len(rows))
    ax.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], hatch=[r[3] for r in rows],
            height=0.62, edgecolor="white", linewidth=1.5)
    for i, r in zip(y, rows):
        ax.text(r[1], i, "  " + fmt(r[1]), va="center", fontsize=10.5, color=INK)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)


def save(fig, name, title, subtitle):
    h = fig.get_figheight()   # title and subtitle placed in inches from the top, so they never overlap
    fig.text(0.5, 1 - 0.15 / h, title, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.5, 1 - 0.6 / h, subtitle, ha="center", va="top", fontsize=11.5, color=MUTED)
    fig.subplots_adjust(top=1 - 1.55 / h)   # room for title, subtitle and the panel titles
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print(OUT / name)


# 1. Speed: one user (decode at 8k context) and 48 requests in flight, per serving setup
SP = get(M, "speed")
SERVERS = [("Base", "base", TEAL, ""), ("Base + MTP", "base-mtp", YELLOW, "//"), ("Finetuned adapter (LoRA)", "lora", CORAL, ""),
           ("Finetuned merged", "merged", BLUE, ""), ("Merged + MTP", "merged-mtp", YELLOW, ""), ("Merged FP8", "fp8", VIOLET, "")]
R13 = Path("data/eval/v3/r13/metrics.json")   # R13 (plan 57): FP8 + MTP together, the top rung of the ladder
if R13.exists():
    SP = {**SP, **json.loads(R13.read_text())["speed"]}
    SERVERS.append(("Merged FP8 + MTP (R13)", "fp8mtp", VIOLET, "//"))
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
fig.subplots_adjust(top=0.8, wspace=0.08)
hbars(a, [(n, get(SP, k)["decode"]["8k"], c, h) for n, k, c, h in SERVERS], lambda v: f"{v:.1f}", "tokens / s, one user, 8k context")
a.set_title("One user waiting", loc="left")
hbars(b, [(n, get(SP, k)["burst48_gen_tok_s"], c, h) for n, k, c, h in SERVERS], lambda v: f"{v:,.0f}", "generated tokens / s, 48 in flight")
b.set_title("Many users at once", loc="left")
save(fig, "1_speed.png", "Serving speed on one L40S", "Merging gives back the adapter's slowdown; MTP speeds one user up, FP8 the busy server; R13 stacks both (measured)")

# 2. Accuracy on dev 300 (thinking on): base and finetuned from R8/R10, the R12 variants beside them
fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), sharex=True)
fig.subplots_adjust(top=0.8, wspace=0.75)
for ax, s in zip(axs, ("s0", "naive_rag", "s2a")):
    rows = [("Base", get(R, f"{s}|on|base")["acc"], TEAL, "")]
    if f"r12-cap|{s}|on-cap|base" in M["cells"]:   # B ran on S0 and RAG only (CAP=lite)
        rows.append(("Base, thinking capped", M["cells"][f"r12-cap|{s}|on-cap|base"]["acc"], TEAL, "//"))
    rows += [("Finetuned adapter", get(R, f"{s}|on|{FT}")["acc"], CORAL, ""),
             ("Finetuned merged", get(M["cells"], f"r12-q|{s}|on|ft-merged")["acc"], BLUE, ""),
             ("Merged FP8", get(M["cells"], f"r12-q|{s}|on|ft-fp8")["acc"], VIOLET, "")]
    hbars(ax, [(n, 100 * v, c, h) for n, v, c, h in rows], lambda v: f"{v:.1f}%", "% fully correct")
    ax.set_title(NAME[s], loc="left")
save(fig, "2_accuracy.png", "Accuracy on 300 dev questions",
     "Merging and FP8 stay within noise of the adapter (±5 points); capping base's thinking costs S1 RAG 8.7 points")

# 3. S3 node thinking (#8): accuracy against output tokens per question
pts = [("Base", get(R, "s2|on|base"), TEAL), ("Finetuned adapter", get(R, f"s2|on|{FT}"), CORAL)]
pts += [(lab, get(M["cells"], f"r12-nodes|s2|{k}|ft-merged"), BLUE) for lab, k in
        (("Router + Planner thinking off", "on-rp"), ("Critic thinking off", "on-c"), ("All three off", "on-rpc"))]
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(top=0.8)
for lab, c, col in pts:
    ax.scatter(c["out_median"], 100 * c["acc"], s=90, color=col, edgecolor="white", linewidth=2, zorder=3)
    below = lab == "Finetuned adapter"   # sits just right of "Critic off": label it underneath
    ax.annotate(f"{lab}\n{100 * c['acc']:.1f}%, {c['out_median']:,.0f} tok", (c["out_median"], 100 * c["acc"]),
                xytext=(8, -30 if below else 6), textcoords="offset points", fontsize=10, color=INK)
ax.set_xscale("log")
ax.set_xticks([1500, 2000, 3000, 5000, 10000, 20000], ["1,500", "2,000", "3,000", "5,000", "10,000", "20,000"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("median output tokens per question (log)", color=MUTED)
ax.set_ylabel("% fully correct", color=MUTED)
ax.set_xlim(1200, 30000)
ax.set_ylim(80, 90)
save(fig, "3_s3_nodes.png", "S3 Multi-Agent Graph: thinking per node",
     "Turning thinking off on Router, Planner and Critic keeps accuracy with a third fewer tokens (dev 300)")

# 4. Waiting: one user per system (measured), and the wait as load grows (S2 ReAct, 60 questions)
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.4))
fig.subplots_adjust(top=0.8, wspace=0.55)
rows = []
for s, t in (("s0", "on"), ("naive_rag", "off"), ("s2a", "on"), ("s2", "on")):
    lab = NAME[s] + (" (thinking off)" if t == "off" else "")
    rows += [(lab + ", base", get(M["cells"], f"r12-c1|{s}|{t}|base")["wall_p50"], TEAL, ""),
             (lab + ", finetuned", get(M["cells"], f"r12-c1|{s}|{t}|{FT}")["wall_p50"], CORAL, "")]
hbars(a, rows, lambda v: f"{v:.0f} s", "median seconds to a full answer, one user (10 questions)")
a.set_title("One user, measured", loc="left")
CC = get(M, "concurrency")
for m, lab, col in (("base", "Base", TEAL), (FT, "Finetuned adapter", CORAL)):
    xs = [1, 4, 16, 48]
    ys = [get(M["cells"], f"r12-c1|s2a|on|{m}")["wall_p50"]] + [get(CC, f"{m}|c{c}")["wall_p50"] for c in xs[1:]]
    b.plot(xs, ys, color=col, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=lab)
    b.annotate(f"{lab}: {ys[-1]:.0f} s", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
               fontsize=10, color=INK, va="center")
b.set_xscale("log")
b.set_xticks(xs, [str(x) for x in xs])
b.set_xlabel("questions in flight at once (log)", color=MUTED)
b.set_ylabel("median seconds to a full answer", color=MUTED)
b.set_title("S2 ReAct Agent under load", loc="left")
b.legend(frameon=False, loc="upper left")
save(fig, "4_wait.png", "How long a user waits", "Alone, the finetune answers 1.6x (S2) to 10x (S0) sooner; under load it waits about half as long (R12, measured)")
