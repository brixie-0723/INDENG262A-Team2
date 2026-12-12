# Capacitated facility location

INDENG 262A · Team 2 · Fall 2026

We study which facilities to open and how to serve customers at minimum cost. In the base model, each site can open or stay closed. In Track C, each open site can have a small or large capacity module.

Run the commands below from the repository root with Python 3.10 or newer. Install dependencies with `python -m pip install -r requirements.txt`. The large instances require a full Gurobi license.

## Part 1 — Build the models

[cfl_data.py](cfl_data.py) generates the sites, customers, capacities and costs. [Team2_Part1.py](Team2_Part1.py) builds both models in Pyomo. Set `plus=True` to add the shipment bounds or `relax=True` to solve the LP relaxation. Run the script to print the small-instance objectives and node counts.

```sh
python Team2_Part1.py
```

## Part 2 — Compute lower bounds

[Team2_Part2_Submission.py](Team2_Part2_Submission.py) evaluates the Lagrangian bound and updates the demand multipliers with the subgradient method. Each command runs a different comparison.

```sh
python Team2_Part2_Submission.py c                     # Compare Lagrangian, LP and integer bounds
python Team2_Part2_Submission.py d --representative    # Compare cold and warm starts for Track C
python Team2_Part2_Submission.py e --verify-milp       # Add the capacity constraint and check the knapsack solution
```

The [full sweep](part2d_results.csv) and [additional Part 2 runs](results/part2/) contain the saved bounds.

## Part 3 — Compare search strategies

[Team2_Part3.py](Team2_Part3.py) runs the baseline and eight variations covering heuristics, branching, feasible starts, search focus and cuts. It records node counts, times and bounds. The [LP and scaling runner](supplementary/pyomo/Team2_Part3.py) handles parts (a) and (f).

```sh
PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part a --families S L
python Team2_Part3.py --output build/benchmark
PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part f --tl-f 60
```

The [saved results](evidence/) include the LP objectives, three search traces and the scaling sweep. In [benchmark_runs.csv](evidence/benchmark_runs.csv), use the 648 rows marked `attempt = original` to compare settings. The retry rows supply additional integer reference values.

To check the saved bounds and runs without starting the solver:

```sh
python3 -m unittest discover -s tests -v
```
