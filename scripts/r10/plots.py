"""R10 write-up charts (plan 53): PNGs from data/eval/v3/r10/ (metrics.json + the judge audits), nothing typed by hand.

Usage: python scripts/r10/plots.py [r10_dir] [out_dir] [model]   (needs the `report` extra: pip install -e ".[report]")
model: the finetuned model drawn against base (default ft-all325a16). ft-fp8mtp (plan 57's serving pick) draws the same
set from data/eval/v3/r13_compare with each server's measured speeds; base's audit rows come from R10's files.
Colours (dataviz validator, all checks pass on white): base teal #2a9d8f, finetuned coral #e76f51, other checkpoints
grey. Public names (user, 2026-12-04): S0 Closed-Book, S1 RAG, S2 ReAct Agent, S3 Multi-Agent Graph; the adapter
ft-all325a16 is "finetuned". Charts that mix thinking modes also get a thinking-on-only twin (`*_on.png`).
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

R10 = Path(sys.argv[1] if len(sys.argv) > 1 else "data/eval/v3/r10")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures/r10")
OUT.mkdir(parents=True, exist_ok=True)
M = json.loads((R10 / "metrics.json").read_text())
C, V = M["cells"], M["vs_base"]
BEST = sys.argv[3] if len(sys.argv) > 3 else "ft-all325a16"
SERVED = BEST != "ft-all325a16"   # a serving setup of the same finetune: measured times, no other checkpoints
BASE_C, FT_C, OTHER_C, INK, MUTED = "#2a9d8f", "#e76f51", "#c4c4c4", "#1f2328", "#6b7280"
if BEST == "ft-fp8mtp":
    FT_C = "#6a4ce2"   # FP8 + MTP is violet in every chart (R12, scripts/r13/plots.py); coral stays the adapter's
COL = {"base": BASE_C, BEST: FT_C}
LABEL = {"base": "Base Qwen3.5-9B", BEST: "Finetuned, FP8 + MTP" if BEST == "ft-fp8mtp" else "Finetuned"}
OTHERS = () if SERVED else ("ft-all195", "ft-all195a16", "ft-all390a16")
NAME = {"s0": "S0 Closed-Book", "naive_rag": "S1 RAG", "s2a": "S2 ReAct Agent", "s2": "S3 Multi-Agent Graph"}
SYS = list(NAME)
TEAL = LinearSegmentedColormap.from_list("teal", ["#f3faf9", "#7cc6bc", "#1d6b62"])
TICKS = FuncFormatter(lambda v, _: f"{v:,.0f}")
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlepad": 12, "axes.labelsize": 12,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 11, "ytick.labelsize": 12,
    "legend.fontsize": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#d0d4da",
    "axes.grid": True, "grid.color": "#eceef1", "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 160,
    "figure.facecolor": "white", "font.family": "DejaVu Sans"})


def cell(s, t, m):
    k = f"{s}|{t}|{m}"
    assert k in C, f"missing cell {k} in metrics.json"
    return C[k]


def figure(rows, cols, w, h, title, subtitle=None, legend=None, wspace=0.3, hspace=0.75):
    """A figure with a fixed header (title, subtitle, legend on their own lines, sized in inches so they never
    overlap) and wide gaps between panels."""
    fig, axs = plt.subplots(rows, cols, figsize=(w, h), squeeze=False)
    head = 0.75 + (0.4 if subtitle else 0) + (0.5 if legend else 0) + 0.55     # + room for the panel titles
    fig.subplots_adjust(top=1 - head / h, wspace=wspace, hspace=hspace)
    fig.text(0.5, 1 - 0.2 / h, title, ha="center", va="top", fontsize=18, fontweight="bold", color=INK)
    y = 0.75
    if subtitle:
        fig.text(0.5, 1 - y / h, subtitle, ha="center", va="top", fontsize=12.5, color=MUTED)
        y += 0.4
    if legend:
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 1 - (y - 0.05) / h), ncol=len(legend),
                   frameon=False, handlelength=1.6, columnspacing=2.4, fontsize=13)
    return fig, axs


def swatches(*keys, extra=()):
    return [plt.Rectangle((0, 0), 1, 1, color=COL[k], label=LABEL[k]) for k in keys] + list(extra)


def bars(ax, labels, pairs, fmt, pct=False, ends=None):
    """Finetuned vs base horizontal bars per label, values printed at the bar ends (or past `ends`, e.g. whiskers)."""
    y = list(range(len(labels)))
    for m, off in ((BEST, -0.2), ("base", 0.2)):
        vals = [p[1 if m == BEST else 0] for p in pairs]
        xs = [100 * v if pct and v is not None else (v or 0) for v in vals]
        ax.barh([i + off for i in y], xs, height=0.36, color=COL[m], edgecolor="white", linewidth=1.5)
        at = [e[1 if m == BEST else 0] for e in ends] if ends else xs
        for i, v, x in zip(y, vals, at):
            ax.text(x, i + off, "  " + (fmt(v) if v is not None else "n/a"), va="center", fontsize=10.5, color=INK)
    ax.set_yticks(y, labels)
    if not ax.yaxis_inverted():   # shared y-axes: a second invert would flip it back
        ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.22)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(OUT / name)


def modes(on_only):
    return ("on",) if on_only else ("on", "off")


def row_labels(on_only):
    return [NAME[s] + ("" if on_only else f"\nthinking {t}") for s in SYS for t in modes(on_only)]


# 1. Pareto: accuracy vs median output tokens
for on_only in (False, True):
    leg = swatches("base", BEST, extra=[plt.Line2D([], [], marker="o", ls="", color=OTHER_C, ms=10,
                                                   label="Other finetuned checkpoints")] if OTHERS else [])
    if not on_only:
        leg += [plt.Line2D([], [], marker=m, ls="", color=MUTED, mfc="none", ms=10, label=lab)
                for m, lab in (("o", "Thinking on"), ("s", "Thinking off"))]
    fig, axs = figure(1, 4, 18, 5.6, "Accuracy vs. tokens spent: the finetune moves every system left",
                      "Evaluation set · arrow = base → finetuned · x axis is log scale", leg)
    for ax, s in zip(axs[0], SYS):
        for t, mk in (("on", "o"), ("off", "s"))[:len(modes(on_only))]:
            # S3 thinking on ran only for two checkpoints (R8 wave 2): plot what exists
            pts = {m: C[f"{s}|{t}|{m}"] for m in (*OTHERS, "base", BEST)
                   if f"{s}|{t}|{m}" in C}
            for m, c in pts.items():
                ax.scatter(max(c["out_median"], 1), 100 * c["acc"], marker=mk, s=150 if m in COL else 80, zorder=3,
                           color=COL.get(m, OTHER_C), edgecolor="white", linewidth=1.8)
            b, f = cell(s, t, "base"), cell(s, t, BEST)
            ax.annotate("", (f["out_median"], 100 * f["acc"]), (b["out_median"], 100 * b["acc"]),
                        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.4, "shrinkA": 9, "shrinkB": 9})
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(TICKS)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(NAME[s])
        ax.set_xlabel("median output tokens per question")
        ax.set_ylim(0, 100)
    axs[0][0].set_ylabel("accuracy (%)")
    save(fig, f"1_pareto{'_on' if on_only else ''}.png")

# 2. Tokens per correct answer
for on_only in (False, True):
    pairs = lambda k: [(cell(s, t, "base")[k], cell(s, t, BEST)[k]) for s in SYS for t in modes(on_only)]  # noqa: E731
    fig, axs = figure(1, 2, 16, 4.2 + 1.1 * len(SYS) * len(modes(on_only)) / 2,
                      "Tokens spent per correct answer (lower is better)",
                      "All tokens over the evaluation set ÷ correct answers · log scale", swatches(BEST, "base"))
    for ax, key, title in ((axs[0][0], "out_per_correct", "Output tokens (reasoning + reply)"),
                           (axs[0][1], "in_per_correct", "Input tokens (prompt, evidence, tool results)")):
        bars(ax, row_labels(on_only), pairs(key), lambda v: f"{v:,.0f}")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(TICKS)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title)
    axs[0][1].set_yticklabels([])
    save(fig, f"2_tokens_per_correct{'_on' if on_only else ''}.png")

# 3. Transitions, thinking on
STATES = ["correct", "partially_correct", "incorrect", "abstained"]
SHORT = ["correct", "partial", "wrong", "abstained"]
fig, axs = figure(1, 4, 19, 5.8, "Where each question went: base (rows) → finetuned (columns), thinking on",
                  "Counts of evaluation-set questions · diagonal = unchanged; below it improved, above it got worse", wspace=0.55)
for ax, s in zip(axs[0], SYS):
    t = V[f"{s}|on|{BEST}"]["transition"]
    grid = [[t[a][b] for b in STATES] for a in STATES]
    assert sum(map(sum, grid)) == cell(s, "on", "base")["n"], "transition counts must cover every row"
    top = max(map(max, grid))
    ax.imshow(grid, cmap=TEAL, vmin=0, vmax=top)
    for i, r in enumerate(grid):
        for j, v in enumerate(r):
            ax.text(j, i, v, ha="center", va="center", fontsize=12, fontweight="bold" if i != j else "normal",
                    color="white" if v > top * 0.55 else INK)
    ax.set_xticks(range(4), SHORT, rotation=30, ha="right")
    ax.set_yticks(range(4), SHORT)
    ax.grid(False)
    ax.set_title(NAME[s])
    ax.set_xlabel("finetuned")
axs[0][0].set_ylabel("base")
save(fig, "3_transitions_on.png")

# 4. S3 Multi-Agent Graph: output tokens by node
NODES = ["router", "planner", "knowledge", "data", "composer", "critic"]
NCOL = ["#3567d8", "#8e6bd6", "#2a9d8f", "#e9a23b", "#e76f51", "#c0392b", "#b0b4ba"]
for on_only in (False, True):
    rows = [(f"{LABEL[m]}" + ("" if on_only else f", thinking {t}"), cell("s2", t, m)["nodes_per_q"])
            for t in modes(on_only) for m in ("base", BEST)]
    leg = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for c, lab in zip(NCOL, NODES + ["other specialists"])]
    fig, axs = figure(1, 1, 14, 2.6 + 1.0 * len(rows), "S3 Multi-Agent Graph: where the output tokens go",
                      "Mean output tokens per question (reasoning + reply) by graph node", leg)
    ax = axs[0][0]
    for i, (_, n) in enumerate(rows):
        left = 0
        vals = [n.get(k, {}).get("out", 0) for k in NODES] + [sum(v["out"] for k, v in n.items() if k not in NODES)]
        for v, c in zip(vals, NCOL):
            ax.barh(i, v, left=left, color=c, edgecolor="white", linewidth=2, height=0.6)
            left += v
        ax.text(left, i, f"  {left:,.0f}", va="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(TICKS)
    ax.margins(x=0.1)
    ax.set_xlabel("output tokens per question")
    save(fig, f"4_s3_nodes{'_on' if on_only else ''}.png")

# 5. Agent hygiene, thinking on (S2 ReAct Agent and S3 Multi-Agent Graph)
items = [("budget_hit", "Ran out of turns", True), ("first_try_json", "Valid JSON on the first try", True),
         ("calls_per_q", "Tool calls per question", False), ("gold_hit_any", "Some search found the source page", True),
         ("failed_rate", "Tool calls that failed", True), ("recovered_share", "Failed calls fixed on the next call", True)]
fig, axs = figure(2, 3, 18, 8.8, "Agent hygiene, thinking on", "Evaluation set, per system",
                  swatches(BEST, "base"))
for ax, (k, title, pct) in zip(axs.flat, items):
    bars(ax, [NAME[s] for s in ("s2a", "s2")], [(cell(s, "on", "base")[k], cell(s, "on", BEST)[k]) for s in ("s2a", "s2")],
         (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.2f}"), pct)
    ax.set_title(title)
for ax in axs[:, 1:].flat:
    ax.set_yticklabels([])
save(fig, "5_agent_hygiene_on.png")

# 6. Reliability
for on_only in (False, True):
    fig, axs = figure(1, 3, 19, 4.6 + 1.1 * len(SYS) * len(modes(on_only)) / 2,
                      "Reliability: how often each model invents, declines, or gets it right",
                      "Share of evaluation-set questions · selective accuracy = correct ÷ answered", swatches(BEST, "base"))
    for ax, (k, title) in zip(axs[0], (("halluc", "Hallucinated (answered, fully wrong)"),
                                       ("abstain", "Declined to answer"), ("selective_acc", "Selective accuracy"))):
        bars(ax, row_labels(on_only), [(cell(s, t, "base")[k], cell(s, t, BEST)[k]) for s in SYS for t in modes(on_only)],
             lambda v: f"{100 * v:.1f}%", True)
        ax.set_title(title)
    for ax in axs[0][1:]:
        ax.set_yticklabels([])
    save(fig, f"6_reliability{'_on' if on_only else ''}.png")


# 7–9. Judge audits (drawn when the full audit files exist)
def audit(kind):
    """Rows of one audit; a served model's folder holds only its own rows, so base's come from R10's file."""
    rows = []
    for d in dict.fromkeys((R10, Path("data/eval/v3/r10"))):
        p = d / f"audit_{kind}.jsonl"
        if p.exists():
            rows += [o for x in p.read_text().splitlines() if x.strip() and len(c := (o := json.loads(x))["cell"].split("|")) < 3 or c[-1] in COL]   # pairwise cells name no model
    return rows or None


if not SERVED and (pw := audit("pairwise")):   # R10's pairwise is base vs the adapter; a served model has none
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from pokesage.eval import rules
    from pokesage.eval.audit import combine
    votes, runs = defaultdict(dict), {}
    for o in pw:
        if o["result"]:
            votes[o["cell"], o["id"]][o["order"]] = o["result"]["winner"]
            runs[o["cell"]] = o["run"].split("|")
    verdict = {c: [{r["id"]: r["verdict"] for r in rules.load(Path("runs") / rid)} for rid in rr] for c, rr in runs.items()}
    panels = (("All 300 questions", lambda c, i: True),
              ("Only questions where exactly one answer was graded correct",
               lambda c, i: (verdict[c][0][i] == "correct") != (verdict[c][1][i] == "correct")))
    fig, axs = figure(1, 2, 19, 5.6, "Blind head-to-head: which answer is better? (thinking on)",
                      "GLM judge, names hidden, both orders; a win = one win and no loss · exploratory: 13/20 agreement with a blind hand check",
                      [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for c, lab in
                       ((FT_C, "Finetuned better"), ("#d9dce1", "Tie"), (BASE_C, "Base better"))], wspace=0.22)
    for ax, (title, keep) in zip(axs[0], panels):
        for i, s_ in enumerate(SYS):
            c = f"{s_}|on"
            cnt = Counter(combine(v["base_first"], v["ft_first"]) for (cc, q), v in votes.items()
                          if cc == c and len(v) == 2 and keep(c, q))
            n, left = sum(cnt.values()), 0
            for k, col in (("ft", FT_C), ("tie", "#d9dce1"), ("base", BASE_C)):
                v = 100 * cnt[k] / n
                ax.barh(i, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.62)
                if v >= 5:
                    ax.text(left + v / 2, i, f"{cnt[k]}", ha="center", va="center", fontsize=12, fontweight="bold",
                            color="white" if k != "tie" else INK)
                left += v
            ax.text(101, i, f" n={n}", va="center", fontsize=11, color=MUTED)
        ax.set_yticks(range(len(SYS)), [NAME[x] for x in SYS])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("share of questions (%) · labels are counts")
    axs[0][1].set_yticklabels([])
    save(fig, "7_pairwise_on.png")

if (tx := audit("taxonomy")):
    CAUSES = ["retrieval_miss", "evidence_insufficient", "distractor", "ignored_evidence", "reasoning_math",
              "premature_stop", "format", "other"]
    CNAME = ["Search missed the page", "Page lacked the fact", "Used the wrong passage", "Ignored the evidence",
             "Reasoning / math slip", "Stopped too early", "Right facts, wrong form", "Other"]
    for on_only in (False, True):
        cells_ = [(s, t) for s in ("naive_rag", "s2a", "s2") for t in modes(on_only)]
        fig, axs = figure(1, len(cells_), 4.4 * len(cells_) + 2.5, 6.6, "Why wrong or partial answers failed",
                          "Wrong or partial answers by main cause · search miss decided by code, the rest by the GLM judge · exploratory: 9/12 agreement with a blind hand check",
                          swatches(BEST, "base"))
        for ax, (s, t) in zip(axs[0], cells_):
            cnt = {m: Counter(o["result"]["cause"] for o in tx if o["result"] and o["cell"] == f"{s}|{t}|{m}")
                   for m in ("base", BEST)}
            bars(ax, CNAME, [(cnt["base"][c], cnt[BEST][c]) for c in CAUSES], lambda v: f"{v}")
            ax.set_title(NAME[s] + ("" if on_only else f"\nthinking {t}"))
        for ax in axs[0][1:]:
            ax.set_yticklabels([])
        save(fig, f"8_failure_causes{'_on' if on_only else ''}.png")

if (fa := audit("faithfulness")):
    LAB = [("supported", "Backed by the evidence"), ("unsupported", "Not in the evidence"),
           ("contradicted", "Contradicts the evidence")]
    cells_ = [(s, "on") for s in ("naive_rag", "s2a", "s2")] + [("naive_rag", "off"), ("s2", "off")]
    share = {}
    for s, t in cells_:
        for m in ("base", BEST):
            cl = [c for o in fa if o["result"] and o["cell"] == f"{s}|{t}|{m}" for c in o["result"]["claims"]]
            share[s, t, m] = {k: sum(c["label"] == k for c in cl) / max(len(cl), 1) for k, _ in LAB}
    for on_only in (False, True):
        use = [c for c in cells_ if c[1] == "on" or not on_only]
        fig, axs = figure(1, 3, 19, 4.4 + 0.9 * len(use), "Faithfulness: do the answer's claims come from the evidence?",
                          "Share of atomic claims in answered questions, GLM judge · exploratory: not hand-checked", swatches(BEST, "base"))
        for ax, (k, title) in zip(axs[0], LAB):
            bars(ax, [NAME[s] + ("" if on_only else f"\nthinking {t}") for s, t in use],
                 [(share[s, t, "base"][k], share[s, t, BEST][k]) for s, t in use], lambda v: f"{100 * v:.1f}%", True)
            ax.set_title(title)
        for ax in axs[0][1:]:
            ax.set_yticklabels([])
        save(fig, f"9_faithfulness{'_on' if on_only else ''}.png")

# 10. Time to answer, one user on an idle GPU (plan 54): estimated from each question's tokens and call graph
for on_only in (False, True):
    fig, axs = figure(1, 2, 17, 4.6 + 1.1 * len(SYS) * len(modes(on_only)) / 2,
                      "How long one user waits for an answer (lower is better)",
                      "Median over the evaluation set · " + ("from each question's tokens and each server's measured "
                      "speed on an idle L40S, no queue · log scale" if SERVED else "estimated from tokens on an idle L40S, "
                      "no queue · whisker = range over the speed constants · log scale"), swatches(BEST, "base"))
    m_ = "_meas" if SERVED else ""
    for ax, key, f, title in ((axs[0][0], f"lat1{m_}_p50", "total", "Full answer ready"),
                              (axs[0][1], f"ttfat1{m_}_p50", "ttfat", "First answer word (after thinking)")):
        pairs = [(cell(s, t, "base")[key], cell(s, t, BEST)[key]) for s in SYS for t in modes(on_only)]
        ends = [(cell(s, t, "base")["lat1_band"][1], cell(s, t, BEST)["lat1_band"][1]) for s in SYS
                for t in modes(on_only)] if key == "lat1_p50" else None
        bars(ax, row_labels(on_only), pairs, lambda v: f"{v:,.0f} s" if v >= 10 else f"{v:.1f} s" if v >= 0.1 else "<0.1 s", ends=ends)
        if ends:    # the band is stored for the full answer only
            for m, off in ((BEST, -0.2), ("base", 0.2)):
                lo, hi = zip(*[cell(s, t, m)["lat1_band"] for s in SYS for t in modes(on_only)])
                mid = [cell(s, t, m)[key] for s in SYS for t in modes(on_only)]
                ax.errorbar(mid, [i + off for i in range(len(mid))], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3,
                            xerr=[[x - a for x, a in zip(mid, lo)], [b - x for x, b in zip(mid, hi)]])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("seconds")
        ax.set_title(title)
    axs[0][1].set_yticklabels([])
    save(fig, f"10_time_to_answer{'_on' if on_only else ''}.png")
