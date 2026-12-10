# Evolutionary Algorithms practical assignment (s5012759, s5003733)

Requirements: Python 3, numpy, ioh (0.4.2), matplotlib (plots only).

## Part I: GA on PBO F18 (LABS, n=50) and F23 (N-Queens, n=49)
    cd Part_I_GA
    python s5012759_s5003733_tuning.py   # tuning, 96,000 evaluations -> prints the selected setting
    python s5012759_s5003733_GA.py       # 20 runs x 5,000 evaluations per problem (seeds 42..61), IOH logs in data/
    python make_plots.py                 # GA_convergence.png from the IOH logs
    python validate_configs.py           # optional post-hoc check of all 12 candidates (not part of tuning)

## Part II: ES on BBOB F1-F24, D in {2, 5, 20}, 25 instances, budget 10,000*D
    cd Part_II_ES
    python s5012759_s5003733_ES.py       # 1,800 runs -> es_summary.csv and IOH logs in data/ (about 1 hour)
    python make_es_plots.py              # ES_20D_ERT.png, ES_ECDF.png, es_table.tex
