# Post-hoc validation (NOT part of the 100k tuning budget): every candidate configuration from the
# tuning script is run 20 times x 5,000 evaluations (seeds 42..61) on F18 and F23, i.e. under the exact
# conditions of the final evaluation. Used in the report only to judge whether tuning picked well.
import numpy as np
from ioh import get_problem, ProblemClass

from s5012759_s5003733_GA import s5012759_s5003733_GA
from s5012759_s5003733_tuning import CANDIDATE_CONFIGS

REF = {18: 8.17, 23: 7.0}

if __name__ == "__main__":
    print("cfg | pop | p_m | p_c | F18 mean (std) | F23 mean (std) | normalised score")
    for index, config in enumerate(CANDIDATE_CONFIGS, start=1):
        means, stds = {}, {}
        for fid, n in ((18, 50), (23, 49)):
            problem = get_problem(fid, dimension=n, instance=1, problem_class=ProblemClass.PBO)
            results = []
            for run in range(20):
                results.append(s5012759_s5003733_GA(problem, **config, evaluation_budget=5000, seed=42 + run))
                problem.reset()
            means[fid], stds[fid] = float(np.mean(results)), float(np.std(results))
        score = (means[18] / REF[18] + means[23] / REF[23]) / 2
        print(f"{index:3d} | {config['population_size']:3d} | {config['mutation_rate']} | {config['crossover_rate']} | "
              f"{means[18]:.4f} ({stds[18]:.3f}) | {means[23]:.2f} ({stds[23]:.2f}) | {score:.4f}", flush=True)
