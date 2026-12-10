
from typing import Dict, List
import numpy as np

from s5012759_s5003733_GA import (
    create_problem,
    s5012759_s5003733_GA
)


budget = 100_000
TARGET_RUN_BUDGET = 5000

CANDIDATE_CONFIGS: List[Dict] = [
    {
        "population_size": 50,
        "mutation_rate": 0.01,
        "crossover_rate": 0.5,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 50,
        "mutation_rate": 0.01,
        "crossover_rate": 0.7,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 50,
        "mutation_rate": 0.01,
        "crossover_rate": 0.8,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 50,
        "mutation_rate": 0.02,
        "crossover_rate": 0.5,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 50,
        "mutation_rate": 0.02,
        "crossover_rate": 0.7,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 50,
        "mutation_rate": 0.02,
        "crossover_rate": 0.8,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.01,
        "crossover_rate": 0.5,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.01,
        "crossover_rate": 0.7,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.01,
        "crossover_rate": 0.8,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.02,
        "crossover_rate": 0.5,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.02,
        "crossover_rate": 0.7,
        "tournament_size": 3,
        "elitism": 2
    },
    {
        "population_size": 100,
        "mutation_rate": 0.02,
        "crossover_rate": 0.8,
        "tournament_size": 3,
        "elitism": 2
    }
]


def run_configuration(problem, config, seed):

    problem.reset()

    fitness = s5012759_s5003733_GA(
        problem,
        population_size=config["population_size"],
        mutation_rate=config["mutation_rate"],
        crossover_rate=config["crossover_rate"],
        tournament_size=config["tournament_size"],
        elitism=config["elitism"],
        evaluation_budget=TARGET_RUN_BUDGET,
        seed=seed
    )

    return float(fitness)


def tune_hyperparameters():

    rng = np.random.default_rng(42)

    best_score = -np.inf
    best_config = None

    total_evaluations = 0

    repetitions_per_config = 4

    # 12 configurations x 4 repetitions x 2 problems x 1041 evaluations
    # = 99,936 evaluations.
    run_budget = 1041

    problem_f18, logger_f18 = create_problem(18, 50)
    problem_f23, logger_f23 = create_problem(23, 49)

    try:

        for index, config in enumerate(CANDIDATE_CONFIGS):

            results_f18 = []
            results_f23 = []

            print(f"\nConfiguration {index + 1}: {config}")

            for repetition in range(repetitions_per_config):

                if total_evaluations + 2 * run_budget > budget:
                    break

                seed_f18 = int(rng.integers(1, 1_000_000))
                seed_f23 = int(rng.integers(1, 1_000_000))

                # F18
                problem_f18.reset()
                before = problem_f18.state.evaluations

                fitness_f18 = s5012759_s5003733_GA(
                    problem_f18,
                    population_size=config["population_size"],
                    mutation_rate=config["mutation_rate"],
                    crossover_rate=config["crossover_rate"],
                    tournament_size=config["tournament_size"],
                    elitism=config["elitism"],
                    evaluation_budget=run_budget,
                    seed=seed_f18
                )

                used_f18 = (
                    problem_f18.state.evaluations - before
                )

                total_evaluations += used_f18
                results_f18.append(float(fitness_f18))

                # F23
                problem_f23.reset()
                before = problem_f23.state.evaluations

                fitness_f23 = s5012759_s5003733_GA(
                    problem_f23,
                    population_size=config["population_size"],
                    mutation_rate=config["mutation_rate"],
                    crossover_rate=config["crossover_rate"],
                    tournament_size=config["tournament_size"],
                    elitism=config["elitism"],
                    evaluation_budget=run_budget,
                    seed=seed_f23
                )

                used_f23 = (
                    problem_f23.state.evaluations - before
                )

                total_evaluations += used_f23
                results_f23.append(float(fitness_f23))

            mean_f18 = np.mean(results_f18)
            mean_f23 = np.mean(results_f23)

            # Normalise using your original baseline means.
            baseline_f18 = 4.12824589336
            baseline_f23 = 6.35

            score = (
                (mean_f18 / baseline_f18) +
                (mean_f23 / baseline_f23)
            ) / 2

            print(f"F18 mean: {mean_f18:.4f}")
            print(f"F23 mean: {mean_f23:.4f}")
            print(f"Combined score: {score:.4f}")

            if score > best_score:
                best_score = score
                best_config = config.copy()

    finally:
        problem_f18.detach_logger()
        problem_f23.detach_logger()
        logger_f18.close()
        logger_f23.close()

    print("\n-----------------------------------")
    print("TUNING COMPLETED")
    print("-----------------------------------")

    print(f"Total evaluations used: {total_evaluations}")

    print("\nBest shared hyperparameters:")
    print(best_config)

    print(f"\nBest combined score: {best_score:.4f}")

    return best_config


if __name__ == "__main__":

    best_config = tune_hyperparameters()

    print("\nFINAL SELECTED PARAMETERS")
    print(best_config)
