from typing import Optional, Tuple
import numpy as np
from ioh import get_problem, logger, ProblemClass

budget = 5000


def s5012759_s5003733_GA(
    problem,
    population_size: int = 50,
    mutation_rate: Optional[float] = None,
    crossover_rate: float = 0.8,
    tournament_size: int = 3,
    elitism: int = 2,
    evaluation_budget: int = budget,
    seed: int = 42,
) -> float:

    # runs a binary-encoded elitist GA with tournament selection, uniform crossover and bit-flip mutation within budget
    rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed)
    dimension = problem.meta_data.n_variables

    if mutation_rate is None:
        mutation_rate = 1.0 / dimension

    if population_size < 2:
        raise ValueError("Population size must be at least 2.")
    if tournament_size < 1:
        raise ValueError("Tournament size must be at least 1.")
    if elitism < 0 or elitism >= population_size:
        raise ValueError("Invalid elitism value.")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("Invalid mutation rate.")
    if not 0.0 <= crossover_rate <= 1.0:
        raise ValueError("Invalid crossover rate.")
    if evaluation_budget < 1:
        raise ValueError("Evaluation budget must be positive.")

    start_evaluations = problem.state.evaluations

    initial_size = min(population_size, evaluation_budget)
    population = rng.integers(0, 2, size=(initial_size, dimension)).astype(int)
    fitness = np.array([float(problem(ind)) for ind in population], dtype=float)

    best_fitness = float(np.max(fitness))

    # picking one parent from the current population via tournament selection
    def tournament_selection() -> np.ndarray:
        candidates = rng.integers(0, len(population), size=tournament_size)
        winner = candidates[int(np.argmax(fitness[candidates]))]
        return population[winner].copy()

    while (problem.state.evaluations - start_evaluations) < evaluation_budget:
        sorted_indices = np.argsort(fitness)[::-1]
        population = population[sorted_indices]
        fitness = fitness[sorted_indices]

        elite_count = min(elitism, len(population))

        new_population = [population[i].copy() for i in range(elite_count)]
        new_fitness = [float(fitness[i]) for i in range(elite_count)]

        remaining_budget = evaluation_budget - (
            problem.state.evaluations - start_evaluations
        )
        offspring_count = min(population_size - elite_count, remaining_budget)

        for _ in range(offspring_count):
            if (problem.state.evaluations - start_evaluations) >= evaluation_budget:
                break

            parent1 = tournament_selection()
            parent2 = tournament_selection()

            if rng.random() < crossover_rate:
                mask = rng.random(dimension) < 0.5
                child = np.where(mask, parent1, parent2)
            else:
                child = parent1.copy()

            mutation_mask = rng.random(dimension) < mutation_rate
            child[mutation_mask] = 1 - child[mutation_mask]

            child_fitness = float(problem(child))

            new_population.append(child)
            new_fitness.append(child_fitness)

            if child_fitness > best_fitness:
                best_fitness = child_fitness

        population = np.array(new_population, dtype=int)
        fitness = np.array(new_fitness, dtype=float)

    return float(best_fitness)


def create_problem(
    fid: int,
    dimension: int,
    instance: int = 1,
    folder_name: str = "run",
) -> Tuple:
    # instantiating an IOHprofiler PBO problem and attach a logger under data/
    problem = get_problem(
        fid,
        dimension=dimension,
        instance=instance,
        problem_class=ProblemClass.PBO,
    )

    l = logger.Analyzer(
        root="data",
        folder_name=folder_name,
        algorithm_name="GA",
        algorithm_info="Genetic Algorithm",
    )

    problem.attach_logger(l)
    return problem, l


def summarize_runs(values) -> dict:
    # computing best, mean, worst and std deviation across a list of run scores
    arr = np.array(values, dtype=float)
    return {
        "best": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "worst": float(np.min(arr)),
        "std": float(np.std(arr)),
    }


if __name__ == "__main__":
    population_size = 50
    mutation_rate = 0.02
    crossover_rate = 0.5
    tournament_size = 3
    elitism = 2
    number_of_runs = 20

    print("\nFINAL EVALUATION: F18 (LABS)")
    results_f18 = []

    for run in range(number_of_runs):
        problem, l = create_problem(18, 50, instance=1, folder_name="run_f18")
        try:
            fitness = s5012759_s5003733_GA(
                problem,
                population_size=population_size,
                mutation_rate=mutation_rate,
                crossover_rate=crossover_rate,
                tournament_size=tournament_size,
                elitism=elitism,
                evaluation_budget=budget,
                seed=42 + run,
            )
            results_f18.append(fitness)
            print(f"F18 | Run {run + 1:2d} | Best fitness: {fitness:.6f}")
        finally:
            problem.reset()
            problem.detach_logger()
            l.close()

    stats_f18 = summarize_runs(results_f18)
    print("\nF18 FINAL STATISTICS")
    print(f"Best fitness: {stats_f18['best']:.6f}")
    print(f"Mean fitness: {stats_f18['mean']:.6f}")
    print(f"Worst fitness: {stats_f18['worst']:.6f}")
    print(f"Standard deviation: {stats_f18['std']:.6f}")

    print("\nFINAL EVALUATION: F23 (N-Queens)")
    results_f23 = []

    for run in range(number_of_runs):
        problem, l = create_problem(23, 49, instance=1, folder_name="run_f23")
        try:
            fitness = s5012759_s5003733_GA(
                problem,
                population_size=population_size,
                mutation_rate=mutation_rate,
                crossover_rate=crossover_rate,
                tournament_size=tournament_size,
                elitism=elitism,
                evaluation_budget=budget,
                seed=42 + run,
            )
            results_f23.append(fitness)
            print(f"F23 | Run {run + 1:2d} | Best fitness: {fitness:.6f}")
        finally:
            problem.reset()
            problem.detach_logger()
            l.close()

    stats_f23 = summarize_runs(results_f23)
    print("\nF23 FINAL STATISTICS")
    print("-----------------------------------")
    print(f"Best fitness: {stats_f23['best']:.6f}")
    print(f"Mean fitness: {stats_f23['mean']:.6f}")
    print(f"Worst fitness: {stats_f23['worst']:.6f}")
    print(f"Standard deviation: {stats_f23['std']:.6f}")

    print("\nFINAL EVALUATION COMPLETED")