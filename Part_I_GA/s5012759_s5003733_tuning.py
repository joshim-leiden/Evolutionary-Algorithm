from typing import Dict, List, Optional
import numpy as np

from s5012759_s5003733_GA import (
    create_problem,
    s5012759_s5003733_GA,
)

budget = 100_000
TARGET_RUN_BUDGET = 5000  # budget of the final evaluation the tuning aims at

CANDIDATE_CONFIGS: List[Dict] = [
    {"population_size": 50, "mutation_rate": 0.01, "crossover_rate": 0.5, "tournament_size": 3, "elitism": 2},
    {"population_size": 50, "mutation_rate": 0.01, "crossover_rate": 0.7, "tournament_size": 3, "elitism": 2},
    {"population_size": 50, "mutation_rate": 0.01, "crossover_rate": 0.8, "tournament_size": 3, "elitism": 2},
    {"population_size": 50, "mutation_rate": 0.02, "crossover_rate": 0.5, "tournament_size": 3, "elitism": 2},
    {"population_size": 50, "mutation_rate": 0.02, "crossover_rate": 0.7, "tournament_size": 3, "elitism": 2},
    {"population_size": 50, "mutation_rate": 0.02, "crossover_rate": 0.8, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.01, "crossover_rate": 0.5, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.01, "crossover_rate": 0.7, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.01, "crossover_rate": 0.8, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.02, "crossover_rate": 0.5, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.02, "crossover_rate": 0.7, "tournament_size": 3, "elitism": 2},
    {"population_size": 100, "mutation_rate": 0.02, "crossover_rate": 0.8, "tournament_size": 3, "elitism": 2},
]


def tune_hyperparameters(tuning_budget: int = budget) -> Optional[Dict]:
    # evaluating candidate configurations across F18/F23 within the tuning budget and returning the top shared setting
    rng = np.random.default_rng(42)

    best_score = -np.inf
    best_config: Optional[Dict] = None

    total_evaluations = 0
    # budget allocation: few repetitions but long runs (40% of the 5,000-evaluation target),
    # because very short runs favour small populations that converge fastest
    # 12 configs x 2 repetitions x 2 problems x 2,000 evals = 96,000 <= 100,000
    repetitions_per_config = 2
    run_budget = 2000

    # normalising by the optimum / best-known value puts both problems on a [.., 1] scale
    # F18: best-known merit factor for n=50 (E=153, Packebusch & Mertens 2016); F23: 7 queens on a 7x7 board
    baseline_f18 = 8.17
    baseline_f23 = 7.0

    problem_f18, logger_f18 = create_problem(18, 50, instance=1, folder_name="tuning_f18")
    problem_f23, logger_f23 = create_problem(23, 49, instance=1, folder_name="tuning_f23")

    try:
        for index, config in enumerate(CANDIDATE_CONFIGS):
            results_f18: List[float] = []
            results_f23: List[float] = []

            print(f"\nConfiguration {index + 1}: {config}")

            for _ in range(repetitions_per_config):
                if total_evaluations + 2 * run_budget > tuning_budget:
                    break

                seed_f18 = int(rng.integers(1, 1_000_000))
                seed_f23 = int(rng.integers(1, 1_000_000))

                # F18 evaluation
                problem_f18.reset()
                before_f18 = problem_f18.state.evaluations
                fitness_f18 = s5012759_s5003733_GA(
                    problem_f18,
                    population_size=config["population_size"],
                    mutation_rate=config["mutation_rate"],
                    crossover_rate=config["crossover_rate"],
                    tournament_size=config["tournament_size"],
                    elitism=config["elitism"],
                    evaluation_budget=run_budget,
                    seed=seed_f18,
                )
                used_f18 = problem_f18.state.evaluations - before_f18
                total_evaluations += used_f18
                results_f18.append(float(fitness_f18))

                # F23 evaluation
                problem_f23.reset()
                before_f23 = problem_f23.state.evaluations
                fitness_f23 = s5012759_s5003733_GA(
                    problem_f23,
                    population_size=config["population_size"],
                    mutation_rate=config["mutation_rate"],
                    crossover_rate=config["crossover_rate"],
                    tournament_size=config["tournament_size"],
                    elitism=config["elitism"],
                    evaluation_budget=run_budget,
                    seed=seed_f23,
                )
                used_f23 = problem_f23.state.evaluations - before_f23
                total_evaluations += used_f23
                results_f23.append(float(fitness_f23))

            if not results_f18 or not results_f23:
                break

            mean_f18 = float(np.mean(results_f18))
            mean_f23 = float(np.mean(results_f23))
            score = ((mean_f18 / baseline_f18) + (mean_f23 / baseline_f23)) / 2.0

            print(f"F18 mean: {mean_f18:.4f}")
            print(f"F23 mean: {mean_f23:.4f}")
            print(f"Combined score: {score:.4f}")

            if score > best_score:
                best_score = score
                best_config = config.copy()

    finally:
        problem_f18.reset()
        problem_f23.reset()
        problem_f18.detach_logger()
        problem_f23.detach_logger()
        logger_f18.close()
        logger_f23.close()

    print("TUNING COMPLETED")
    print(f"Total evaluations used: {total_evaluations}")
    print("\nBest shared hyperparameters:")
    print(best_config)
    print(f"\nBest combined score: {best_score:.4f}")

    return best_config


if __name__ == "__main__":
    best_config = tune_hyperparameters()
    print("\nFINAL SELECTED PARAMETERS")
    print(best_config)