# Convergence plot for the final 20-run evaluation, read from the IOH logs in data/run_f18 and data/run_f23
# (produced by `python s5012759_s5003733_GA.py`). Output: GA_convergence.png
import glob
import numpy as np
import matplotlib.pyplot as plt

BUDGET = 5000
REFERENCE = {18: (8.17, "best known (8.17)"), 23: (7.0, "optimum (7)")}
TITLES = {18: "F18 LABS, n = 50", 23: "F23 N-Queens, n = 49"}
BLUE, BLUE_LIGHT, INK, MUTED = "#257de0", "#b6d5f8", "#1f1f1f", "#8a8a8a"


def load_runs(fid):
    # each run in the .dat file starts with a header line; rows are (evaluation, best-so-far y) at improvements
    path = glob.glob(f"data/run_f{fid}/**/IOHprofiler_f{fid}_DIM*.dat", recursive=True)[0]
    runs, cur = [], []
    for line in open(path):
        if line.startswith("evaluations"):
            if cur:
                runs.append(cur)
            cur = []
        elif line.strip():
            e, y = line.split()[:2]
            cur.append((int(e), float(y)))
    if cur:
        runs.append(cur)
    return runs


def best_so_far(run, grid):
    ev = np.array([p[0] for p in run])
    y = np.maximum.accumulate(np.array([p[1] for p in run]))
    idx = np.searchsorted(ev, grid, side="right") - 1
    return np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan)


grid = np.arange(1, BUDGET + 1)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, fid in zip(axes, (18, 23)):
    runs = load_runs(fid)
    curves = np.array([best_so_far(r, grid) for r in runs])
    q25, med, q75 = np.nanpercentile(curves, [25, 50, 75], axis=0)
    ax.fill_between(grid, q25, q75, color=BLUE_LIGHT, linewidth=0, label="interquartile range")
    ax.plot(grid, med, color=BLUE, linewidth=2, label=f"median of {len(runs)} runs")
    ref, ref_label = REFERENCE[fid]
    ax.axhline(ref, color=MUTED, linestyle="--", linewidth=1)
    ax.text(BUDGET, ref, ref_label, ha="right", va="bottom", fontsize=8, color=MUTED)
    lo = 0 if fid == 23 else 1
    ax.set_ylim(lo, ref * 1.08)
    ax.set_xlim(0, BUDGET)
    ax.set_title(TITLES[fid], fontsize=10, color=INK)
    ax.set_xlabel("function evaluations", fontsize=9)
    ax.set_ylabel("best-so-far fitness", fontsize=9)
    ax.tick_params(labelsize=8, colors="#555555")
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08))
plt.tight_layout()
plt.savefig("GA_convergence.png", dpi=300)
print("Saved GA_convergence.png")
