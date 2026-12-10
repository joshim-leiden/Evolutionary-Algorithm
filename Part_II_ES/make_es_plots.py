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


def plot_20d_ert(trajectories, fname="ES_20D_ERT.png"):
    dim = 20
    budget = 10_000 * dim
    erts = []
    succ_counts = []

    for fid in FIDS:
        tlist = [
            trajectories[(dim, fid, inst)]
            for inst in INSTANCES
            if (dim, fid, inst) in trajectories
        ]
        ert, succ = compute_ert(tlist, ERT_TARGET, budget)
        erts.append(ert)
        succ_counts.append(succ)

    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    x = np.arange(1, 25)
    erts_arr = np.array(erts, dtype=float)
    succ_arr = np.array(succ_counts, dtype=int)
    solved_mask = ~np.isnan(erts_arr)

    if np.any(solved_mask):
        ax.bar(
            x[solved_mask],
            erts_arr[solved_mask],
            color="#2b6cb0",
            label=f"ERT (target Δf ≤ {ERT_TARGET:g})",
        )
        max_y = float(np.nanmax(erts_arr)) * 1.6
    else:
        max_y = float(budget)

    for xi, sc in zip(x[~solved_mask], succ_arr[~solved_mask]):
        ax.bar(xi, max_y, color="#edf2f7", edgecolor="#a0aec0", hatch="//")
        ax.text(
            xi,
            max_y * 0.55,
            f"{sc}/25",
            ha="center",
            va="center",
            rotation=90,
            fontsize=7.5,
            color="#4a5568",
        )

    for xi, ert, sc in zip(x[solved_mask], erts_arr[solved_mask], succ_arr[solved_mask]):
        if sc < 25:
            ax.text(xi, ert * 1.12, f"{sc}/25", ha="center", va="bottom", fontsize=7, color="#1a202c")

    ax.set_yscale("log")
    ax.set_ylim(10, max_y * 2.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{i}" for i in x], fontsize=8.5)
    ax.set_xlabel("BBOB Function (20D)")
    ax.set_ylabel("Expected Running Time (ERT, log scale)")
    ax.set_title(f"Fixed-Target ERT Across All 24 BBOB Functions in 20D (Target Δf = {ERT_TARGET:g})")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(bbox_to_anchor=(0.5, 1.15), loc="center", ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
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
        ax.plot(budget_grid, ecdf_vals, linewidth=2.0, label=f"Dim {dim} ({len(dim_trajs)} runs)")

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
            color="black",
            linewidth=2.0,
            label=f"All Dimensions ({len(trajectories)} runs)",
        )

    ax.set_xscale("log")
    ax.set_xlim(1, 10_000)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Normalized Function Evaluations (Evaluations / Dimension)")
    ax.set_ylabel("Fraction of (Run, Target) Pairs Solved (ECDF)")
    ax.set_title("Empirical Cumulative Distribution Function (ECDF) Across BBOB Suite")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fname}")


if __name__ == "__main__":
    trajs = parse_ioh_json_logs("data")
    print(f"Loaded {len(trajs)} run trajectories from IOH JSON/DAT logs.")
    plot_20d_ert(trajs, "ES_20D_ERT.png")
    plot_ecdf(trajs, "ES_ECDF.png")
