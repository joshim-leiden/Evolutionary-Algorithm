import math
import csv
import io
import statistics
from contextlib import redirect_stdout
from typing import List, Optional, Tuple

import numpy as np
# you need to install this package `ioh`. Please see documentations here:
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

budget = 50000
dimension = 10


def _repair_bounds(x: np.ndarray, lower: float = -5.0,
                   upper: float = 5.0) -> np.ndarray:
    """Keep continuous candidate solutions inside the BBOB domain."""
    return np.clip(x, lower, upper)


def _rotation_matrix_from_angles(dim: int,
                                 angles: np.ndarray) -> np.ndarray:
    """Build an orthogonal matrix from Givens rotation angles."""
    rotation = np.eye(dim, dtype=float)
    index = 0

    for i in range(dim):
        for j in range(i + 1, dim):
            theta = float(angles[index])
            index += 1

            cosine = math.cos(theta)
            sine = math.sin(theta)

            row_i = rotation[i].copy()
            row_j = rotation[j].copy()

            rotation[i] = cosine * row_i - sine * row_j
            rotation[j] = sine * row_i + cosine * row_j

    return rotation


def s5012759_s5003733_ES(
    problem,
    mu: int = 4,
    lam: int = 16,
    selection_mode: str = "comma",
    recombination_mode: str = "intermediate",
    mutation_mode: str = "individual_sigma",
    initial_sigma: float = 1.5,
    max_evaluations: Optional[int] = None,
    seed: Optional[int] = None,
):
    """
    Generational Evolution Strategy for continuous BBOB minimization.

    Supported choices:
      selection_mode: "comma" = (mu, lambda), "plus" = (mu + lambda)
      recombination_mode: "intermediate" or "global"
      mutation_mode: "one_sigma", "individual_sigma", or "correlated"

    The function follows the professor's template and does not need
    to return a value. IOH records each objective evaluation.
    """
    rng = np.random.default_rng(seed)
    dim = problem.meta_data.n_variables

    run_budget = (
        max_evaluations if max_evaluations is not None
        else 10_000 * dim
    )

    if run_budget <= 0:
        raise ValueError("The evaluation budget must be positive.")
    if selection_mode not in ("comma", "plus"):
        raise ValueError("selection_mode must be 'comma' or 'plus'.")
    if recombination_mode not in ("intermediate", "global"):
        raise ValueError(
            "recombination_mode must be 'intermediate' or 'global'."
        )
    if mutation_mode not in (
        "one_sigma", "individual_sigma", "correlated"
    ):
        raise ValueError(
            "mutation_mode must be 'one_sigma', "
            "'individual_sigma', or 'correlated'."
        )
    if initial_sigma <= 0:
        raise ValueError("initial_sigma must be positive.")

    mu = max(1, int(mu))
    lam = max(2, int(lam))
    mu = min(mu, lam)

    tau = 1.0 / math.sqrt(2.0 * math.sqrt(dim))
    tau_prime = 1.0 / math.sqrt(2.0 * dim)
    beta_angle = 0.0873

    number_of_angles = dim * (dim - 1) // 2
    min_sigma = 1e-8
    max_sigma = 5.0

    start_evaluations = problem.state.evaluations

    def evaluate_individual(x: np.ndarray) -> float:
        bounded_x = _repair_bounds(x)
        return float(problem(bounded_x.tolist()))

    # Random initial parent population.
    parents_x: List[np.ndarray] = []
    parents_s: List[np.ndarray] = []
    parents_a: List[np.ndarray] = []
    parents_f: List[float] = []

    initial_count = min(
        mu, run_budget - (problem.state.evaluations - start_evaluations)
    )

    for _ in range(initial_count):
        if problem.state.evaluations - start_evaluations >= run_budget:
            break

        x0 = rng.uniform(-5.0, 5.0, size=dim)
        s0 = np.full(dim, initial_sigma, dtype=float)
        a0 = np.zeros(number_of_angles, dtype=float)

        f0 = evaluate_individual(x0)

        parents_x.append(x0)
        parents_s.append(s0)
        parents_a.append(a0)
        parents_f.append(f0)

    if not parents_x:
        return None, None, problem.state.evaluations - start_evaluations

    # Track the best solution found during the entire run (not just survivors).
    best_fitness = min(parents_f)
    best_evaluation = problem.state.evaluations - start_evaluations

    # Sort parents from lowest (best) to highest objective value.
    order = np.argsort(parents_f)
    parents_x = [parents_x[i] for i in order]
    parents_s = [parents_s[i] for i in order]
    parents_a = [parents_a[i] for i in order]
    parents_f = [parents_f[i] for i in order]

    def recombine() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        parent_count = len(parents_x)

        if parent_count == 1:
            return (
                parents_x[0].copy(),
                parents_s[0].copy(),
                parents_a[0].copy(),
            )

        if recombination_mode == "global":
            # Each coordinate is sampled from a randomly chosen parent.
            x_indices = rng.integers(0, parent_count, size=dim)
            s_indices = rng.integers(0, parent_count, size=dim)

            x_recombined = np.array(
                [parents_x[x_indices[d]][d] for d in range(dim)]
            )
            s_recombined = np.array(
                [parents_s[s_indices[d]][d] for d in range(dim)]
            )

            if number_of_angles > 0:
                a_indices = rng.integers(
                    0, parent_count, size=number_of_angles
                )
                a_recombined = np.array(
                    [
                        parents_a[a_indices[k]][k]
                        for k in range(number_of_angles)
                    ]
                )
            else:
                a_recombined = np.zeros(0, dtype=float)

            return x_recombined, s_recombined, a_recombined

        # Intermediate recombination of two randomly selected parents.
        i1, i2 = rng.choice(parent_count, size=2, replace=False)

        x_recombined = 0.5 * (parents_x[i1] + parents_x[i2])
        s_recombined = 0.5 * (parents_s[i1] + parents_s[i2])

        if number_of_angles > 0:
            a_recombined = 0.5 * (
                parents_a[i1] + parents_a[i2]
            )
        else:
            a_recombined = np.zeros(0, dtype=float)

        return x_recombined, s_recombined, a_recombined

    def mutate(
        x_recombined: np.ndarray,
        s_recombined: np.ndarray,
        a_recombined: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        global_factor = math.exp(tau_prime * float(rng.normal()))

        if mutation_mode == "one_sigma":
            sigma_value = float(
                np.clip(
                    s_recombined[0] * global_factor,
                    min_sigma,
                    max_sigma,
                )
            )
            new_sigmas = np.full(dim, sigma_value, dtype=float)
            new_x = (
                x_recombined
                + sigma_value * rng.normal(size=dim)
            )
            return _repair_bounds(new_x), new_sigmas, a_recombined

        local_factors = np.exp(tau * rng.normal(size=dim))
        new_sigmas = np.clip(
            s_recombined * global_factor * local_factors,
            min_sigma,
            max_sigma,
        )

        if mutation_mode == "correlated" and number_of_angles > 0:
            new_angles = (
                a_recombined
                + beta_angle * rng.normal(size=number_of_angles)
            )
            new_angles = (
                (new_angles + math.pi) % (2.0 * math.pi)
            ) - math.pi

            rotation = _rotation_matrix_from_angles(dim, new_angles)
            scaled_noise = new_sigmas * rng.normal(size=dim)
            new_x = x_recombined + rotation @ scaled_noise

            return _repair_bounds(new_x), new_sigmas, new_angles

        # Individual sigma mutation (one strategy parameter per coordinate).
        new_x = x_recombined + new_sigmas * rng.normal(size=dim)
        return _repair_bounds(new_x), new_sigmas, a_recombined

    # Generational ES loop.
    while problem.state.evaluations - start_evaluations < run_budget:
        remaining = (
            run_budget
            - (problem.state.evaluations - start_evaluations)
        )
        generation_size = min(lam, remaining)

        if generation_size <= 0:
            break

        offspring_x: List[np.ndarray] = []
        offspring_s: List[np.ndarray] = []
        offspring_a: List[np.ndarray] = []
        offspring_f: List[float] = []

        for _ in range(generation_size):
            if problem.state.evaluations - start_evaluations >= run_budget:
                break

            x_rec, s_rec, a_rec = recombine()
            x_child, s_child, a_child = mutate(x_rec, s_rec, a_rec)
            f_child = evaluate_individual(x_child)
            current_evaluations = problem.state.evaluations - start_evaluations
            if f_child < best_fitness:
                best_fitness = f_child
                best_evaluation = current_evaluations

            offspring_x.append(x_child)
            offspring_s.append(s_child)
            offspring_a.append(a_child)
            offspring_f.append(f_child)

        if not offspring_x:
            break

        # Select the next generation. BBOB is a minimization benchmark.
        if selection_mode == "plus":
            pool_x = parents_x + offspring_x
            pool_s = parents_s + offspring_s
            pool_a = parents_a + offspring_a
            pool_f = parents_f + offspring_f
        else:
            # Comma selection: parents are not eligible for survival.
            pool_x = offspring_x
            pool_s = offspring_s
            pool_a = offspring_a
            pool_f = offspring_f

        keep_count = min(mu, len(pool_x))
        best_indices = np.argsort(pool_f)[:keep_count]

        parents_x = [pool_x[i] for i in best_indices]
        parents_s = [pool_s[i] for i in best_indices]
        parents_a = [pool_a[i] for i in best_indices]
        parents_f = [pool_f[i] for i in best_indices]

    evaluations_used = problem.state.evaluations - start_evaluations
    return best_fitness, best_evaluation, evaluations_used


def create_problem(fid: int, dim: int = dimension, instance: int = 1):
    # Declaration of problems to be tested.
    problem = get_problem(
        fid,
        dimension=dim,
        instance=instance,
        problem_class=ProblemClass.BBOB,
    )

    # Create default logger compatible with IOHanalyzer.
    # 'root' indicates where the output files are stored.
    # Compress the folder 'run' and upload it to IOHanalyzer if required.
    l = logger.Analyzer(
        root="data",
        folder_name="run",
        algorithm_name="evolution strategy",
        algorithm_info="Practical assignment part2 of the EA course",
    )

    # Attach the logger to the problem.
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    # Full benchmark settings from the assignment.
    dimensions_to_run = [2, 5, 20]
    instances_to_run = list(range(1, 26))
    fids_to_run = list(range(1, 25))

    es_settings = {
        "mu": 4,
        "lam": 16,
        "selection_mode": "comma",
        "recombination_mode": "intermediate",
        "mutation_mode": "individual_sigma",
        "initial_sigma": 1.5,
    }

    # One row is stored for every function/dimension/instance run.
    all_results = []

    for dim in dimensions_to_run:
        run_budget = 10_000 * dim

        for fid in fids_to_run:
            function_results = []

            for instance in instances_to_run:
                prob, _logger = create_problem(
                    fid=fid,
                    dim=dim,
                    instance=instance,
                )

                try:
                    best_fitness, best_eval, evals_used = (
                        s5012759_s5003733_ES(
                            prob,
                            **es_settings,
                            max_evaluations=run_budget,
                            seed=42 + fid * 1000 + instance * 10 + dim,
                        )
                    )
                finally:
                    # Keep the IOH data files, but suppress its lengthy
                    # per-run JSON printout in the terminal.
                    with redirect_stdout(io.StringIO()):
                        _logger.close()

                row = {
                    "dimension": dim,
                    "function_id": fid,
                    "instance": instance,
                    "best_fitness": best_fitness,
                    "evaluations_to_best": best_eval,
                    "evaluations_used": evals_used,
                }
                all_results.append(row)
                function_results.append(best_fitness)

            # Print one compact summary after all 25 instances of this
            # function and dimension have finished.
            valid = [v for v in function_results if v is not None]
            if valid:
                mean_value = statistics.mean(valid)
                std_value = statistics.stdev(valid) if len(valid) > 1 else 0.0
                print(
                    f"Dimension {dim:2d} | F{fid:02d} | "
                    f"runs={len(valid):2d} | "
                    f"best={min(valid):.6g} | "
                    f"mean={mean_value:.6g} | "
                    f"worst={max(valid):.6g} | "
                    f"std={std_value:.6g}"
                )

    # Save all individual run results in one CSV file.
    csv_filename = "es_summary.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "dimension",
            "function_id",
            "instance",
            "best_fitness",
            "evaluations_to_best",
            "evaluations_used",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print("\\n========== EXPERIMENT FINISHED ==========")
    print(f"Individual run results saved to: {csv_filename}")
    print("\\nSUMMARY BY DIMENSION AND FUNCTION")
    print(
        "DIM | FID | RUNS | BEST | MEAN | WORST | STD | "
        "AVG EVALS TO BEST"
    )

    # Recalculate and print a final summary table from the stored rows.
    for dim in dimensions_to_run:
        for fid in fids_to_run:
            group = [
                r for r in all_results
                if r["dimension"] == dim
                and r["function_id"] == fid
                and r["best_fitness"] is not None
            ]
            if not group:
                continue

            values = [r["best_fitness"] for r in group]
            evals_to_best = [r["evaluations_to_best"] for r in group]
            std_value = statistics.stdev(values) if len(values) > 1 else 0.0

            print(
                f"{dim:3d} | {fid:3d} | {len(group):4d} | "
                f"{min(values):.6g} | {statistics.mean(values):.6g} | "
                f"{max(values):.6g} | {std_value:.6g} | "
                f"{statistics.mean(evals_to_best):.1f}"
            )
