import matplotlib.pyplot as plt
import numpy as np

f18_runs = [
    3.462604, 4.448399, 3.315650, 4.325260, 3.462604,
    4.208754, 3.709199, 4.325260, 3.993610, 3.894081,
    4.578755, 3.894081, 3.993610, 3.894081, 3.993610,
    4.208754, 3.623188, 3.993610, 4.448399, 3.894081,
]
f23_runs = [
    6.0, 6.0, 7.0, 6.0, 7.0, 6.0, 7.0, 6.0, 6.0, 6.0,
    6.0, 7.0, 7.0, 7.0, 6.0, 6.0, 6.0, 7.0, 6.0, 6.0,
]

configs = [
    ("F18 (LABS, n=50)", f18_runs, "F18.png", "Tuned GA Best Fitness Across 20 Runs (F18)"),
    ("F23 (N-Queens, n=49)", f23_runs, "F23.png", "Tuned GA Best Fitness Across 20 Runs (F23)"),
]

for _, vals, fname, title in configs:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    runs = np.arange(1, len(vals) + 1)
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals))

    ax.plot(runs, vals, marker="o", linewidth=1.5, label="Run best fitness")
    ax.axhline(mean_val, linestyle="--", linewidth=1.2, label=f"Mean ({mean_val:.4f})")
    ax.fill_between(
        runs,
        mean_val - std_val,
        mean_val + std_val,
        alpha=0.2,
        label="±1 Std. Dev.",
    )
    ax.set_title(title)
    ax.set_xlabel("Run")
    ax.set_ylabel("Best Fitness")
    ax.set_xticks(runs)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close(fig)