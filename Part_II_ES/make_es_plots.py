import glob
import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt

TARGETS = np.logspace(2, -8, 51)  # Precision targets Δf = f(x) - f_opt from 10^2 down to 10^-8
ERT_TARGET = 1e-1                 # Fixed target for 20D ERT plot
DIMENSIONS = [2, 5, 20]
FIDS = list(range(1, 25))
INSTANCES = list(range(1, 26))


def parse_dat_runs(dat_path, target_y):
  
    with open(dat_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        return []

    header_tokens = lines[0].split()
    eval_idx = 0
    best_y_idx = None
    for i, tok in enumerate(header_tokens):
        low = tok.lower()
        if low in ("evaluations", "evals", "calls"):
            eval_idx = i
        elif low in ("best_y", "best-so-far-y", "best_so_far_f", "f(x)", "y", "raw_y"):
            best_y_idx = i
    if best_y_idx is None:
        best_y_idx = 1 if len(header_tokens) > 1 else 0

    runs = []
    cur = []
    for line in lines[1:]:
        if line.lower().startswith("evaluations"):
            if cur:
                runs.append(cur)
                cur = []
            continue
        parts = line.split()
        try:
            ev = int(float(parts[eval_idx]))
            raw_y = float(parts[best_y_idx])
            delta_f = max(raw_y - target_y, 1e-12)
            cur.append((ev, delta_f))
        except (IndexError, ValueError):
            continue

    if cur:
        runs.append(cur)

    return runs


def parse_ioh_json_logs(data_root="data"):

    trajectories = {}
    json_files = sorted(glob.glob(os.path.join(data_root, "**", "IOHprofiler_*.json"), recursive=True))

    for jpath in json_files:
        run_dir = os.path.dirname(jpath)
        try:
            with open(jpath, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue

        fid = meta.get("function_id") or meta.get("funcId")
        if fid is None:
            m = re.search(r"_f(\d+)_", os.path.basename(jpath))
            if m:
                fid = int(m.group(1))
        fid = int(fid)

        for scenario in meta.get("scenarios", []):
            dim = int(scenario.get("dimension", 0))
            if dim not in DIMENSIONS:
                continue

            for rinfo in scenario.get("runs", []):
                inst = int(rinfo.get("instance", 0))
                target_y = float(rinfo.get("target_y", rinfo.get("optimum", 0.0)))
                rel_path = rinfo.get("path", "")
                dat_path = os.path.join(run_dir, rel_path) if rel_path else ""

                if not dat_path or not os.path.exists(dat_path):
                    matches = glob.glob(
                        os.path.join(run_dir, "**", f"IOHprofiler_f{fid}_DIM{dim}.dat"),
                        recursive=True,
                    )
                    if matches:
                        dat_path = matches[0]

                if not dat_path or not os.path.exists(dat_path):
                    continue

                runs_in_dat = parse_dat_runs(dat_path, target_y)
                same_dat_runs = [
                    r for r in scenario.get("runs", [])
                    if r.get("path", "") == rinfo.get("path", "")
                ]
                slot = next((idx for idx, item in enumerate(same_dat_runs) if item is rinfo), 0)
                if slot < len(runs_in_dat):
                    trajectories[(dim, fid, inst)] = runs_in_dat[slot]

    return trajectories


def compute_ert(trajs_for_func, target, budget):
    evals_sum = 0
    successes = 0
    for traj in trajs_for_func:
        hit_eval = next((ev for ev, df in traj if df <= target), None)
        if hit_eval is not None:
            evals_sum += hit_eval
            successes += 1
        else:
            evals_sum += budget
    if successes == 0:
        return np.nan, 0
    return evals_sum / successes, successes


FUNCTION_NAMES = [
    "Sphere", "Ellipsoid", "Rastrigin", "Bueche-Rastrigin", "Linear Slope", "Attractive Sector",
    "Step Ellipsoid", "Rosenbrock", "Rosenbrock rot.", "Ellipsoid rot.", "Discus", "Bent Cigar",
    "Sharp Ridge", "Different Powers", "Rastrigin rot.", "Weierstrass", "Schaffers F7", "Schaffers F7 cond.",
    "Griewank-Rosenbrock", "Schwefel", "Gallagher 101", "Gallagher 21", "Katsuura", "Lunacek bi-Rastrigin",
]
BLUE, MUTED, INK = "#257de0", "#8a8a8a", "#1f1f1f"
DIM_COLORS = {2: "#257de0", 5: "#f47230", 20: "#00b894"}


def plot_20d_ert(trajectories, fname="ES_20D_ERT.png"):
    # fixed-target ERT (log-log) against target precision for each of the 24 functions in 20D
    dim = 20
    budget = 10_000 * dim
    fig, axes = plt.subplots(4, 6, figsize=(12, 7.6), sharex=True, sharey=True)
    for fid, ax in zip(FIDS, axes.ravel()):
        tlist = [trajectories[(dim, fid, inst)] for inst in INSTANCES if (dim, fid, inst) in trajectories]
        erts, succ_at_01 = [], 0
        for tgt in TARGETS:
            ert, succ = compute_ert(tlist, tgt, budget)
            erts.append(ert)
        _, succ_at_01 = compute_ert(tlist, ERT_TARGET, budget)
        ax.plot(TARGETS, erts, color=BLUE, linewidth=1.8, marker="o", markersize=1.6)
        if np.all(np.isnan(np.array(erts, dtype=float))):
            ax.text(0.5, 0.45, "no target $\\leq 10^2$\nreached", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7.5, color="#555555")
        ax.axhline(budget, color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_title(f"F{fid} {FUNCTION_NAMES[fid - 1]}", fontsize=8, color=INK)
        ax.text(0.04, 0.92, f"{succ_at_01}/25 reach 0.1", transform=ax.transAxes, fontsize=6.5,
                color="#555555", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e2, 1e-8)
        ax.set_ylim(10, 1e8)
        ax.grid(True, which="major", color="#e6e6e6", linewidth=0.5)
        ax.tick_params(labelsize=7, colors="#555555")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("target $\\Delta f$", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("ERT (evaluations)", fontsize=8)
    fig.suptitle("Fixed-target ERT of the (15,105)-ES on the 24 BBOB functions, D = 20 "
                 "(25 instances; dashed line = budget $2\\cdot10^5$)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"Saved {fname}")


def plot_ecdf(trajectories, fname="ES_ECDF.png"):
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    budget_grid = np.logspace(0, 4, 200)  # evals / dim from 1 to 10,000

    for dim in DIMENSIONS:
        dim_trajs = [
            trajectories[(dim, fid, inst)]
            for fid in FIDS
            for inst in INSTANCES
            if (dim, fid, inst) in trajectories
        ]
        if not dim_trajs:
            continue

        hit_norm_evals = []
        for traj in dim_trajs:
            evs = np.array([p[0] / dim for p in traj], dtype=float)
            dfs = np.array([p[1] for p in traj], dtype=float)
            for tgt in TARGETS:
                idx = np.where(dfs <= tgt)[0]
                hit_norm_evals.append(evs[idx[0]] if len(idx) > 0 else np.inf)

        hit_norm_evals = np.array(hit_norm_evals)
        ecdf_vals = [np.mean(hit_norm_evals <= b) for b in budget_grid]
        ax.plot(budget_grid, ecdf_vals, linewidth=2.0, color=DIM_COLORS[dim], label=f"D = {dim} ({len(dim_trajs)} runs)")

    all_hits = []
    for (dim, fid, inst), traj in trajectories.items():
        evs = np.array([p[0] / dim for p in traj], dtype=float)
        dfs = np.array([p[1] for p in traj], dtype=float)
        for tgt in TARGETS:
            idx = np.where(dfs <= tgt)[0]
            all_hits.append(evs[idx[0]] if len(idx) > 0 else np.inf)

    if all_hits:
        all_hits = np.array(all_hits)
        ax.plot(
            budget_grid,
            [np.mean(all_hits <= b) for b in budget_grid],
            linestyle="--",
            color=INK,
            linewidth=2.0,
            label=f"all dimensions ({len(trajectories)} runs)",
        )

    ax.set_xscale("log")
    ax.set_xlim(1, 10_000)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("evaluations / D")
    ax.set_ylabel("fraction of (run, target) pairs reached")
    ax.set_title("ECDF of the (15,105)-ES over 24 BBOB functions x 25 instances, 51 targets $10^2$ to $10^{-8}$", fontsize=10)
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")


def write_latex_table(csv_path="es_summary.csv", fname="es_table.tex"):
    # per function and dimension: median final precision and number of the 25 runs with delta f <= 1e-8
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    lines = []
    for fid in FIDS:
        cells = [f"F{fid} & {FUNCTION_NAMES[fid - 1]}"]
        for dim in DIMENSIONS:
            prec = [max(float(r["best_precision"]), 0.0) for r in rows
                    if int(r["dimension"]) == dim and int(r["function_id"]) == fid]
            med = float(np.median(prec))
            med_txt = "0" if med == 0 else (f"{med:.1e}".replace("e-0", "e-").replace("e+0", "e+"))
            if med != 0:
                mant, ex = med_txt.split("e")
                med_txt = f"${mant}\\cdot10^{{{int(ex)}}}$"
            solved = sum(p <= 1e-8 for p in prec)
            cells.append(f"{med_txt} & {solved}")
        lines.append(" & ".join(cells) + r" \\")
    open(fname, "w").write("\n".join(lines) + "\n")
    print(f"Saved {fname}")


if __name__ == "__main__":
    trajs = parse_ioh_json_logs("data")
    print(f"Loaded {len(trajs)} run trajectories from IOH JSON/DAT logs.")
    plot_20d_ert(trajs, "ES_20D_ERT.png")
    plot_ecdf(trajs, "ES_ECDF.png")
    write_latex_table("es_summary.csv", "es_table.tex")
