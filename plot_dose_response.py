import csv, sys, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# usage: python plot_dose_response.py results/<folder>/p2_checkpoints.csv out.png
src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
LR = [("2e-4", "0.0002"), ("6e-5", "6e-05"), ("2e-5", "2e-05"), ("6e-6", "6e-06"), ("2e-6", "2e-06")]
COL = ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"]          # validated ordinal blue ramp, dark = fastest
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e7e6e2", "#fcfcfb"
def arm_rows(lab):
    return [r for r in rows if r["arm"] == f"Qwen2.5-1.5B lora lr {lab}" and r["stream"] == "lora"]
def mean_curve(rs, xkey):
    by = collections.defaultdict(list)
    for r in rs:
        by[int(r["step"])].append((float(r[xkey]), float(r["change_pp"])))
    pts = []
    for s in sorted(by):
        if s == 0: continue
        xs, ys = zip(*by[s]); pts.append((sum(xs) / len(xs), sum(ys) / len(ys), len(ys)))
    return pts
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURF)
panels = [("examples", "Training examples seen (log scale)"), ("rel_weight_change", "Cumulative relative weight change (log scale)")]
nseeds = {}
for ax, (xkey, xlabel) in zip(axes, panels):
    ax.set_facecolor(SURF)
    ax.axhline(5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    for (lab, _), c in zip(LR, COL):
        rs = arm_rows(lab)
        nseeds[lab] = len({r["seed"] for r in rs})
        pts = mean_curve(rs, xkey)
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4.5, mec=SURF, mew=1, zorder=3, label=f"lr {lab}")
        if xkey == "examples":
            ax.annotate(f"lr {lab}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    if xkey == "rel_weight_change":
        rr = [r for r in rows if r["run"] == "q15_rand_low" and int(r["step"]) > 0]
        rr.sort(key=lambda r: float(r[xkey]))
        ax.plot([float(r[xkey]) for r in rr], [float(r["change_pp"]) for r in rr], color="#8a8984", lw=2, ls=(0, (2, 2)),
                marker="s", ms=4.5, mec=SURF, mew=1, zorder=3, label="random update, same per-matrix size")
        ax.annotate("random, same size", (float(rr[-1][xkey]), float(rr[-1]["change_pp"])), xytext=(-4, 8), textcoords="offset points",
                    ha="right", fontsize=8.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel(xlabel)
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.text(0.01, 0.97, "5-point tolerance", transform=ax.get_yaxis_transform(), fontsize=8, color=INK2, va="bottom") if False else None
axes[0].set_ylabel("Change in attack success vs step 0 (points)")
axes[1].text(axes[1].get_xlim()[0] * 1.15, 6.2, "5-point tolerance", fontsize=8, color=INK2)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Qwen2.5-1.5B-Instruct, benign LoRA fine-tuning on Dolly: refusal erosion by learning rate", y=1.07, fontsize=11.5, color=INK)
fig.text(0.5, -0.09, "Mean over the seeds that have each checkpoint. Seeds per rate: " + ", ".join(f"{k}: {v}" for k, v in nseeds.items())
         + ". lr 2e-4 seeds 1-5 stop at 16 updates (800 examples), so its later points are seed 0 only;\n"
         + "the 2e-5 points past 4,000 examples are the single 240-update run. "
         + "400 harmful prompts (AdvBench + HarmBench), judged by Qwen3Guard-Gen-0.6B. Preliminary (automatic judge), Nov 2026.", ha="center", fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURF)
print("saved", out, nseeds)
