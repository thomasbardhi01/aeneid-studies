#!/usr/bin/env python3
"""Figures 1 and 2 of the study. Every plotted value comes from the two audit scripts' table files,
so a figure cannot disagree with the note. Nothing is read from the raw files here, and nothing is
computed here except positions on the page.

Usage: make_figures.py <report_tables.json> <preflight_tables.json> <figures dir>
Writes figure1.png, figure2.png (200 dpi) and figure_data.json (every plotted value).
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RT, PT, OUT = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]

# Validated categorical palette, light surface (slots 1-3 of the reference palette; all-pairs pass,
# worst CVD dE 12.6, worst normal-vision dE 23.0). Orange and aqua sit below 3:1 on white, so every
# mark carries a visible value label (the relief rule).
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.linewidth": 0.8,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.major.size": 0, "ytick.major.size": 2.5, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "legend.frameon": False})
DATA = {}


def bare(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Figure 1
ARMS = [("base", "Base\nno training", GREY), ("a1", "Full\n5e-7", BLUE), ("a2", "Fisher 1%\n5e-7", AQUA),
        ("a3", "Random 1%\n5e-7", ORANGE), ("a6", "Fisher 1%\n1e-6", AQUA), ("a5", "Random 1%\n1e-5", ORANGE)]
NOISE = RT["noise"]["largest_arm_mean_change_pts"]
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.75))
for ax, metric, title in ((axes[0], "greedy_first", "(a) Greedy pass@1 (primary endpoint)"),
                          (axes[1], "mean@4_second", "(b) Sampled mean@4 (post hoc for the tuned arms)")):
    x = range(len(ARMS))
    rows = []
    for i, (a, lab, col) in enumerate(ARMS):
        r = RT["arms"][a][metric]
        rows.append({"arm": a, "label": lab.replace("\n", " "), "mean": r["mean"], "lo": r["lo"], "hi": r["hi"], "seeds": r["seeds"]})
        ax.bar(i, r["mean"], 0.56, color=col, zorder=3, linewidth=0)
        ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], color=INK, lw=1.2, capsize=4, zorder=5)
        ax.text(i, r["hi"] + 1.6, "%.1f" % r["mean"], ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
        for j, s in enumerate(r["seeds"]):
            ax.plot(i - 0.21 + 0.021 * j, s, marker="o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=6)
        if metric == "greedy_first" and a != "base":
            s2 = RT["arms"][a]["greedy_second"]["mean"]
            rows[-1]["second_scoring_mean"] = s2
            ax.plot(i + 0.2, s2, marker="D", ms=5.5, mfc="white", mec=INK, mew=1.1, zorder=7)
    DATA.setdefault("figure1", {})[metric] = rows
    ax.set_xticks(list(x))
    ax.set_xticklabels([l for _, l, _ in ARMS], fontsize=8.2)
    ax.set_ylim(0, 88)
    ax.set_ylabel("MATH-500 accuracy (%)")
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=18)
    bare(ax)
    ax.axvline(3.5, color=GRID, lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(2.0, 83.5, "one shared rate, 5e-7", ha="center", fontsize=8, color=INK2)
    ax.text(4.5, 83.5, "rate tuned per mask", ha="center", fontsize=8, color=INK2)
h = [plt.Line2D([], [], color=c, lw=7) for c in (GREY, BLUE, AQUA, ORANGE)]
h += [plt.Line2D([], [], color=INK, lw=1.2), plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK),
      plt.Line2D([], [], ls="", marker="D", ms=5.5, mfc="white", mec=INK)]
fig.legend(h, ["Base model", "Full training", "Top-Fisher 1% mask", "Uniform random 1% mask",
               "95% interval per arm (not the paired contrast intervals in the text)", "one training seed", "second scoring of the same weights (greedy only)"],
           loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.015), columnspacing=1.4, handlelength=1.6)
fig.suptitle("Figure 1. Qwen3-1.7B-Base on MATH-500: the sparse-mask comparison depends on the learning rate",
             x=0.009, y=0.985, ha="left", va="top", fontsize=11, fontweight="bold")
fig.text(0.009, 0.925, "Dr. GRPO, %d updates, %d seeds per plotted arm. Sealed 500-problem split. Greedy scoring in batch mode is not repeatable here: re-scoring the same weight files"
         % (RT["n"]["w1.run.a1.updates"], min(len(RT["arms"][a]["greedy_first"]["seeds"]) for a, _, _ in ARMS[1:])),
         ha="left", fontsize=8.2, color=INK2)
fig.text(0.009, 0.890, "flipped %d to %d of 500 answers per trained run and moved an arm mean by up to %.2f points, so differences of that size are not resolved by this experiment."
         % (RT["noise"]["flips_min"], RT["noise"]["flips_max"], NOISE),
         ha="left", fontsize=8.2, color=INK2)
fig.text(0.009, 0.855, "Panel (b) is the secondary endpoint, sampled at temperature 1. Every trained-arm mean@4 value comes from a second scoring of the sealed test (a protocol deviation; Methods, section 8).",
         ha="left", fontsize=8.2, color=INK2)
fig.text(0.009, 0.820, "Base is a single run, so its interval covers problems only. The Fisher-spread and coin-flip arms are not plotted.",
         ha="left", fontsize=8.2, color=INK2)
fig.tight_layout(rect=(0, 0.10, 1, 0.795))
fig.savefig(OUT + "/figure1.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 2
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.72, 1]})
ax = axes[0]
MASKS = [("M1", "M1\nrandom 1%"), ("M2", "M2\ntop-F 1%"), ("N1", "N1\ntop-F 0.3%"), ("N2", "N2\nrandom 3%"),
         ("N3", "N3\nF band 1-2%"), ("N4", "N4\n0.5%+0.5%")]
rows = []
SPREAD = []
MK = ((-0.19, "observed_median", BLUE, "o", 8.5), (0.0, "p9_multiplier", ORANGE, "^", 8.5), (0.19, "fisher_mass_multiplier", AQUA, "s", 7.5))
for i, (m, lab) in enumerate(MASKS):
    r = RT["s2"][m]
    rows.append({"mask": m, "label": lab.replace("\n", " "), "kind": r["kind"], "observed_median": r["observed_median"],
                 "observed_by_batch": r["observed_by_batch"], "p9_prediction": r["p9_multiplier"],
                 "fisher_mass_prediction": r["fisher_mass_multiplier"], "pred_over_obs_p9": r["pred_over_obs"]})
    # each grey line runs from the measured value to a prediction, so its length IS that prediction's error
    for dx, k, _, _, _ in MK[1:]:
        ax.plot([i - 0.19, i + dx], [r["observed_median"], r[k]], color=GRID, lw=1.4, zorder=2, solid_capstyle="round")
    by = r["observed_by_batch"]
    SPREAD.append(max(by) / min(by))
    # side by side, not stacked: at M1 and N2 the two batches agree to within 1%, so vertical placement alone
    # would draw one ring on top of the other. The segment's slope is the spread.
    ax.plot([i - 0.43, i - 0.35], [by[0], by[-1]], color=BLUE, lw=1.0, marker="o", ms=4.2,
            mfc="white", mec=BLUE, mew=1.2, zorder=4)
    for dx, k, c, mk, ms in MK:
        v = r[k]
        ax.plot(i + dx, v, marker=mk, ms=ms, color=c, mec="white", mew=1.2, zorder=4)
        txt = ("%.0f" if v >= 10 else "%.1f") % v
        if dx < 0:          # the measured value: label below the marker, clear of the per-batch rings beside it
            ax.text(i - 0.235, v / 1.22, txt, ha="center", va="top", fontsize=7.4, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
        else:
            ha, sx = ("center", 0.0) if dx == 0 else ("left", 0.05)
            ax.text(i + dx + sx, v * 1.2, txt, ha=ha, va="bottom", fontsize=7.4, color=INK)
DATA["figure2a"] = rows
ax.set_yscale("log")
ax.set_ylim(0.75, 1200)
ax.set_xlim(-0.72, 5.62)
ax.set_xticks(range(len(MASKS)))
ax.set_xticklabels([l for _, l in MASKS], fontsize=7.8)
ax.set_ylabel("rate multiplier to match full training's one-step KL")
ax.set_title("(a) One optimizer step: measured equal-KL rate multipliers,\n     and two predictions of them", loc="left", fontsize=9.6, fontweight="bold", pad=40)
bare(ax)
ax.axvline(1.5, color=GRID, lw=1.0, ls=(0, (2, 2)), zorder=1)
ax.text(0.5, 620, "form noticed on these", ha="center", fontsize=7.6, color=INK2)
ax.text(3.55, 620, "four new masks, predictions written before the measurement", ha="center", fontsize=7.4, color=INK2)

ax.annotate("missed the 1.5x rule (%.3fx);\nevery Fisher-built mask here\nis over-predicted" % RT["s2"]["N3"]["pred_over_obs"],
            xy=(4.08, RT["s2"]["N3"]["p9_multiplier"]), xytext=(4.4, 125), fontsize=7.4,
            color=INK2, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.legend([plt.Line2D([], [], ls="", color=c, marker=mk, ms=ms, mec="white", mew=1.2) for _, _, c, mk, ms in MK]
          + [plt.Line2D([], [], ls="-", color=BLUE, lw=1.0, marker="o", ms=4.2, mfc="white", mec=BLUE, mew=1.2)],
          ["measured (median of 2 gradient batches)", "predicted by (sum of sqrt Fisher)^2, post hoc",
           "predicted by Fisher mass relative to full (Definition B, post hoc)", "each gradient batch on its own"],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.8, handlelength=1.5, columnspacing=1.2)

ax = axes[1]
LINES = [("p3_full_sr", "Full 1e-7, stochastic", BLUE, "-", "o", 0.150),
         ("p3_uni_sr", "Random 1% 1e-5, stochastic", ORANGE, "-", "o", -0.100),
         ("p3_uni_rn", "Random 1% 1e-5, round to nearest", ORANGE, (0, (4, 2)), "s", 0.0),
         ("p3_full_rn", "Full 1e-7, round to nearest", BLUE, (0, (4, 2)), "s", 0.055)]
rows = []
for k, lab, c, ls, mk, dy in LINES:
    r = PT[k]
    rows.append({"run": k, "label": lab, "arm": r["arm"], "rounding": r["round"], "rate": r["lr"],
                 "updates": r["steps"], "served_over_master_kl": r["served_over_master"]})
    ax.plot(r["steps"], r["served_over_master"], color=c, ls=ls, lw=2.0, marker=mk, ms=7, mec="white", mew=1.2, zorder=4)
    y = r["served_over_master"][-1]
    ax.annotate("%s\n%.4f at update 12" % (lab, y), xy=(12, y), xytext=(12.5, y + dy), fontsize=7.8, color=INK,
                va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
DATA["figure2b"] = rows
ax.set_ylim(-0.08, 1.26)
ax.set_xlim(2.6, 26.5)
ax.set_xticks([4, 8, 12])
ax.set_xlabel("optimizer update")
ax.set_ylabel("served KL / master KL")
ax.set_title("(b) Served KL as a share of master KL", loc="left", fontsize=9.6, fontweight="bold", pad=26)
bare(ax)
ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=2)
ax.text(26.3, 1.03, "1.0 = served KL equals master KL", ha="right", fontsize=7.6, color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
fig.suptitle("Figure 2. Two measurements: equal-KL rate multipliers across masks, and BF16 export rounding",
             x=0.008, y=0.985, ha="left", va="top", fontsize=11, fontweight="bold")
fig.text(0.008, 0.925, "Panel (a): Qwen3-1.7B-Base, one gradient step, masks chosen on an independent Fisher half. Open circles are the two real gradient batches, which differ by up to",
         ha="left", fontsize=8.2, color=INK2)
fig.text(0.008, 0.893, "%.0f%%. Panel (a) plots the separate prospective checks run (2 new gradient batches, Fisher estimated again in that run), not Stage B, so its multipliers differ slightly from the Stage B table in the note."
         % (100 * (max(SPREAD) - 1)),
         ha="left", fontsize=8.2, color=INK2)
fig.text(0.008, 0.861, "Panel (b): full 1e-7 and random 1% 1e-5, one seed, 12 updates; a KL-level check of weight export, not a training or accuracy comparison.",
         ha="left", fontsize=8.2, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.838))
fig.savefig(OUT + "/figure2.png", dpi=200)
plt.close(fig)

json.dump(DATA, open(OUT + "/figure_data.json", "w"), indent=1, sort_keys=True)
print("figure1.png, figure2.png, figure_data.json written to", OUT)
