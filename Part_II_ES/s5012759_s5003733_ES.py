import csv
import io
import math
import statistics
from contextlib import redirect_stdout
from typing import List, Optional, Tuple

import numpy as np
from ioh import get_problem, logger, ProblemClass

budget = 50000
dimension = 10


def _repair_bounds(
    x: np.ndarray, lower: float = -5.0, upper: float = 5.0
) -> np.ndarray:
    # clipping candidate coordinates to the valid BBOB search bounds
    return np.clip(x, lower, upper)


def _rotation_matrix_from_angles(dim: int, angles: np.ndarray) -> np.ndarray:
    # constructing an orthogonal Givens rotation matrix from pairwise rotation angles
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
    mu: int = 15,
    lam: int = 105,
    selection_mode: str = "comma",
    recombination_mode: str = "intermediate",
    mutation_mode: str = "individual_sigma",
    initial_sigma: float = 1.5,
    max_evaluations: Optional[int] = None,
    seed: Optional[int] = None,
):
    # running a generational evolution strategy on a BBOB problem using self-adaptation and selecting within budget
    rng = np.random.default_rng(seed)
    dim = int(problem.meta_data.n_variables)

    run_budget = (
        int(max_evaluations) if max_evaluations is not None else 10_000 * dim
    )

    if run_budget <= 0:
        raise ValueError("The evaluation budget must be positive.")
    if selection_mode not in ("comma", "plus"):
        raise ValueError("selection_mode must be 'comma' or 'plus'.")
    if recombination_mode not in ("intermediate", "global"):
        raise ValueError(
            "recombination_mode must be 'intermediate' or 'global'."
        )
    if mutation_mode not in ("one_sigma", "individual_sigma", "correlated"):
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

    start_evaluations = int(problem.state.evaluations)

    def evaluate_individual(x: np.ndarray) -> float:
        bounded_x = _repair_bounds(x)
        return float(problem(bounded_x.tolist()))

    # random initial parent population
    parents_x: List[np.ndarray] = []
    parents_s: List[np.ndarray] = []
    parents_a: List[np.ndarray] = []
    parents_f: List[float] = []

    initial_count = min(
        mu, run_budget - (int(problem.state.evaluations) - start_evaluations)
    )

    for _ in range(initial_count):
        if int(problem.state.evaluations) - start_evaluations >= run_budget:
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
        return None, None, int(problem.state.evaluations) - start_evaluations

    # tracking the best solution found during the entire run (not just survivors).
    best_fitness = min(parents_f)
    best_evaluation = int(problem.state.evaluations) - start_evaluations

    # sorting parents from lowest (best) to highest objective value
    order = np.argsort(parents_f, kind="stable")
    parents_x = [parents_x[int(i)] for i in order]
    parents_s = [parents_s[int(i)] for i in order]
    parents_a = [parents_a[int(i)] for i in order]
    parents_f = [parents_f[int(i)] for i in order]

    def recombine() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        parent_count = len(parents_x)

        if parent_count == 1:
            return (
                parents_x[0].copy(),
                parents_s[0].copy(),
                parents_a[0].copy(),
            )

        if recombination_mode == "global":
            # each coordinate is sampled from a randomly chosen parent
            x_indices = rng.integers(0, parent_count, size=dim)
            s_indices = rng.integers(0, parent_count, size=dim)

            x_recombined = np.array(
                [parents_x[int(x_indices[d])][d] for d in range(dim)],
                dtype=float,
            )
            s_recombined = np.array(
                [parents_s[int(s_indices[d])][d] for d in range(dim)],
                dtype=float,
            )

            if number_of_angles > 0:
                a_indices = rng.integers(
                    0, parent_count, size=number_of_angles
                )
                a_recombined = np.array(
                    [
                        parents_a[int(a_indices[k])][k]
                        for k in range(number_of_angles)
                    ],
                    dtype=float,
                )
            else:
                a_recombined = np.zeros(0, dtype=float)

            return x_recombined, s_recombined, a_recombined

        # intermediate recombination of two randomly selected parents
        i1, i2 = rng.choice(parent_count, size=2, replace=False)
        i1, i2 = int(i1), int(i2)

        x_recombined = 0.5 * (parents_x[i1] + parents_x[i2])
        s_recombined = 0.5 * (parents_s[i1] + parents_s[i2])

        if number_of_angles > 0:
            a_recombined = 0.5 * (parents_a[i1] + parents_a[i2])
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
            new_x = x_recombined + sigma_value * rng.normal(size=dim)
            return _repair_bounds(new_x), new_sigmas, a_recombined

        local_factors = np.exp(tau * rng.normal(size=dim))
        new_sigmas = np.clip(
            s_recombined * global_factor * local_factors,
            min_sigma,
            max_sigma,
        )

        if mutation_mode == "correlated" and number_of_angles > 0:
            new_angles = a_recombined + beta_angle * rng.normal(
                size=number_of_angles
            )
            new_angles = (
                (new_angles + math.pi) % (2.0 * math.pi)
            ) - math.pi

            rotation = _rotation_matrix_from_angles(dim, new_angles)
            scaled_noise = new_sigmas * rng.normal(size=dim)
            new_x = x_recombined + rotation @ scaled_noise

            return _repair_bounds(new_x), new_sigmas, new_angles

        # individual sigma mutation (one strategy parameter per coordinate)
        new_x = x_recombined + new_sigmas * rng.normal(size=dim)
        return _repair_bounds(new_x), new_sigmas, a_recombined

    # generational ES loop
    while int(problem.state.evaluations) - start_evaluations < run_budget:
        remaining = run_budget - (
            int(problem.state.evaluations) - start_evaluations
        )
        generation_size = min(lam, remaining)

        if generation_size <= 0:
            break

        offspring_x: List[np.ndarray] = []
        offspring_s: List[np.ndarray] = []
        offspring_a: List[np.ndarray] = []
        offspring_f: List[float] = []

        for _ in range(generation_size):
            if int(problem.state.evaluations) - start_evaluations >= run_budget:
                break

            x_rec, s_rec, a_rec = recombine()
            x_child, s_child, a_child = mutate(x_rec, s_rec, a_rec)
            f_child = evaluate_individual(x_child)
            current_evaluations = (
                int(problem.state.evaluations) - start_evaluations
            )
            if f_child < best_fitness:
                best_fitness = f_child
                best_evaluation = current_evaluations

            offspring_x.append(x_child)
            offspring_s.append(s_child)
            offspring_a.append(a_child)
            offspring_f.append(f_child)

        if not offspring_x:
            break

        # selecting the next generation
        # BBOB is minimization benchmark
        if selection_mode == "plus":
            pool_x = parents_x + offspring_x
            pool_s = parents_s + offspring_s
            pool_a = parents_a + offspring_a
            pool_f = parents_f + offspring_f
        else:
            # comma selection- parents are not eligible for survival
            pool_x = offspring_x
            pool_s = offspring_s
            pool_a = offspring_a
            pool_f = offspring_f

        keep_count = min(mu, len(pool_x))
        # stable sort: ties (e.g. on plateaus of F7) are broken identically on every platform
        best_indices = np.argsort(pool_f, kind="stable")[:keep_count]

        parents_x = [pool_x[int(i)] for i in best_indices]
        parents_s = [pool_s[int(i)] for i in best_indices]
        parents_a = [pool_a[int(i)] for i in best_indices]
        parents_f = [pool_f[int(i)] for i in best_indices]

    evaluations_used = int(problem.state.evaluations) - start_evaluations
    return best_fitness, best_evaluation, evaluations_used


def create_problem(fid: int, dim: int = dimension, instance: int = 1):
    # declaration of the BBOB problem to be tested
    return get_problem(
        fid,
        dimension=dim,
        instance=instance,
        problem_class=ProblemClass.BBOB,
    )


def create_logger(folder_name: str = "run"):
    # creating a logger compatible with IOHanalyzer; one logger collects all runs of a dimension
    return logger.Analyzer(
        root="data",
        folder_name=folder_name,
        algorithm_name="evolution strategy",
        algorithm_info="(15,105)-ES, comma, intermediate, individual_sigma",
    )


# suggested configuration (used for all 1,800 benchmark runs in the report);
# chosen over (4,16), plus selection, one-sigma, correlated and global variants in a 5D/20D comparison
ES_SETTINGS = {
    "mu": 15,
    "lam": 105,
    "selection_mode": "comma",
    "recombination_mode": "intermediate",
    "mutation_mode": "individual_sigma",
    "initial_sigma": 1.5,
}

DIMENSIONS = [2, 5, 20]
INSTANCES = list(range(1, 26))
FIDS = list(range(1, 25))
CSV_FIELDS = [
    "dimension",
    "function_id",
    "instance",
    "best_fitness",
    "optimum",
    "best_precision",
    "evaluations_to_best",
    "evaluations_used",
]


def run_benchmark(dimensions_to_run: List[int]) -> List[dict]:
    # running the ES on every function/instance of the given dimensions; every run has its own fixed seed
    all_results = []

    for dim in dimensions_to_run:
        run_budget = 10_000 * dim
        _logger = create_logger(folder_name=f"run_{dim}D")

        for fid in FIDS:
            function_precisions = []

            for instance in INSTANCES:
                prob = create_problem(fid=fid, dim=dim, instance=instance)
                prob.attach_logger(_logger)
                try:
                    best_fitness, best_eval, evals_used = s5012759_s5003733_ES(
                        prob,
                        **ES_SETTINGS,
                        max_evaluations=run_budget,
                        seed=42 + fid * 1000 + instance * 10 + dim,
                    )
                    optimum = float(prob.optimum.y)
                finally:
                    prob.reset()
                    prob.detach_logger()

                precision = best_fitness - optimum  # delta f = f(x_best) - f_opt
                all_results.append(
                    {
                        "dimension": dim,
                        "function_id": fid,
                        "instance": instance,
                        "best_fitness": best_fitness,
                        "optimum": optimum,
                        "best_precision": precision,
                        "evaluations_to_best": best_eval,
                        "evaluations_used": evals_used,
                    }
                )
                function_precisions.append(precision)

            # one compact summary line after all 25 instances (in terms of delta f)
            print(
                f"Dimension {dim:2d} | F{fid:02d} | runs={len(function_precisions):2d} | "
                f"median df={statistics.median(function_precisions):.3e} | "
                f"best df={min(function_precisions):.3e} | "
                f"worst df={max(function_precisions):.3e} | "
                f"solved(df<=1e-8)={sum(p <= 1e-8 for p in function_precisions)}/25",
                flush=True,
            )

        with redirect_stdout(io.StringIO()):
            _logger.close()

    return all_results


def write_csv(rows: List[dict], csv_filename: str = "es_summary.csv") -> None:
    with open(csv_filename, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    # full benchmark: 3 dimensions x 24 functions x 25 instances = 1,800 runs, budget 10,000 * D each
    results = run_benchmark(DIMENSIONS)
    write_csv(results, "es_summary.csv")
    print("\nEXPERIMENT FINISHED")
    print("Individual run results saved to: es_summary.csv")
    print("IOH logs saved to: data/run_2D, data/run_5D, data/run_20D")
