"""Figure: metadata shortcut audit of the SIMBA training data (tfs_ms2_merged_ref_auto, train split).

Values come from the audit run (logs/audit_metadata.log):
  (a) share of training compounds measured with more than one value of each field;
  (b) how often the two spectra of a training pair share the field value, per structural-similarity
      (MCES) bin, with one random spectrum per compound as in training;
  (c) ROC AUC of "same value" for separating similar (MCES < 5) from dissimilar (MCES >= 10) pairs;
      0.5 = the field says nothing about structural similarity.
Ionization method is the only field whose agreement tracks structural similarity.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACCENT, MUTED = "#257de0", "#a3a3a3"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FIELDS = ["Ionization method", "Ion activation", "Adduct", "Ion mode", "Collision energy"]
OVERLAP = [2.3, 62.1, 62.4, 43.9, 99.6]  # % compounds with >1 value
BINS = ["0–2", "2–5", "5–10", "10–20", ">20"]
AGREE = {  # fraction of pairs sharing the value, per MCES bin
    "Ionization method": [0.959, 0.950, 0.915, 0.768, 0.590],
    "Ion activation": [0.710, 0.684, 0.667, 0.706, 0.721],
    "Adduct": [0.403, 0.363, 0.306, 0.353, 0.369],
    "Ion mode": [0.660, 0.616, 0.579, 0.616, 0.634],
    "Collision energy": [0.072, 0.050, 0.051, 0.049, 0.048],  # exact CE match
}
AUC = [0.636, 0.486, 0.503, 0.497, 0.502]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.35, 1]})
color = [ACCENT if f == "Ionization method" else MUTED for f in FIELDS]
order = list(range(len(FIELDS)))[::-1]  # ionization method on top


def hbars(ax, values, fmt):
    ax.barh([FIELDS[i] for i in order], [values[i] for i in order], height=0.5,
            color=[color[i] for i in order], edgecolor="white", linewidth=2)
    for y, i in enumerate(order):
        ax.text(values[i], y, fmt(values[i]), va="center", ha="left", color=TEXT,
                fontsize=9, fontweight="bold" if i == 0 else "normal")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)


# (a) compound overlap
ax = axes[0]
hbars(ax, OVERLAP, lambda v: f"  {v:.1f}%")
ax.set_xlim(0, 115); ax.set_xlabel("Training compounds with >1 value (%)")
ax.set_title("(a) Values cover the same compounds?", loc="left", fontsize=11)

# (b) agreement by similarity bin
ax = axes[1]
x = range(len(BINS))
LABEL_NUDGE = {"Ion mode": 6, "Ionization method": -7}  # keep end labels apart (points)
for f, ys in AGREE.items():
    hl = f == "Ionization method"
    ax.plot(x, ys, color=ACCENT if hl else MUTED, lw=2.6 if hl else 1.6,
            marker="o", ms=8 if hl else 6, markeredgecolor="white", markeredgewidth=1.5, zorder=3 if hl else 2)
    ax.annotate(f + (" (exact)" if f == "Collision energy" else ""), (len(BINS) - 1, ys[-1]),
                xytext=(10, LABEL_NUDGE.get(f, 0)), textcoords="offset points", va="center",
                color=TEXT if hl else TEXT2, fontsize=9, fontweight="bold" if hl else "normal")
ax.set_xticks(list(x), BINS); ax.set_xlim(-0.2, len(BINS) - 1 + 1.6); ax.set_ylim(0, 1.02)
ax.set_xlabel("MCES distance of the pair (structurally similar → dissimilar)")
ax.set_ylabel("Pairs sharing the value")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("(b) Does sharing a value track structural similarity?", loc="left", fontsize=11)

# (c) AUC as dots on stems from the 0.5 "no information" line
ax = axes[2]
for y, i in enumerate(order):
    hl = i == 0
    c = ACCENT if hl else MUTED
    ax.plot([0.5, AUC[i]], [y, y], color=c, lw=2.6 if hl else 1.6, solid_capstyle="round", zorder=2)
    ax.plot(AUC[i], y, "o", color=c, ms=10 if hl else 7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    right = AUC[i] >= 0.5
    ax.annotate(f"{AUC[i]:.2f}", (AUC[i], y), xytext=(9 if right else -9, 0), textcoords="offset points",
                ha="left" if right else "right", va="center", color=TEXT, fontsize=9,
                fontweight="bold" if hl else "normal")
ax.set_yticks(range(len(order)), [FIELDS[i] for i in order])
ax.axvline(0.5, color=TEXT2, lw=1, ls="--", zorder=1)
ax.annotate("no information", (0.5, -0.6), xytext=(4, 0), textcoords="offset points", color=TEXT2, fontsize=8, va="center")
ax.set_ylim(-0.8, len(FIELDS) - 0.5); ax.set_xlim(0.44, 0.68)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.set_xlabel("AUC: same value → similar pair (MCES < 5)")
ax.set_title("(c) How much does it reveal?", loc="left", fontsize=11)

fig.suptitle("Metadata shortcut audit (training data): only ionization method encodes structural similarity",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"/data/paper_graphs/metadata_shortcut_audit.{ext}", dpi=300, bbox_inches="tight")
print("saved /data/paper_graphs/metadata_shortcut_audit.png")
