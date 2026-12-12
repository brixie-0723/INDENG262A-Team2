# Capacitated facility location

INDENG 262A · Team 2 · Fall 2026

We compare facility-location models in which each site can open, stay closed, or, in Track C, open at one of two sizes.

## Code

Run these commands from the repository root with Python 3.10+ and Gurobi. Install the Python packages with `python -m pip install -r requirements.txt`.

| Part | Script | What it does |
|---|---|---|
| 1 | [part1.py](src/part1.py) | Builds the base and Track C models and compares their LP and integer solutions. |
| 2 | [part2.py](src/part2.py) | Computes Lagrangian bounds and compares starting multipliers and capacity constraints. |
| 3(b–e) | [part3.py](src/part3.py) | Compares nine branch-and-bound settings and records the search traces. |
| 3(a, f) | [part3_lp_scaling.py](src/part3_lp_scaling.py) | Runs the independent LP check and the 60-second scaling experiment. |

```sh
python src/part1.py
python src/part2.py c
python src/part2.py d --representative
python src/part2.py e --verify-milp
python src/part3_lp_scaling.py --part a --families S L
python src/part3.py --output build/benchmark
python src/part3_lp_scaling.py --part f --tl-f 60
```

The scripts share an [instance generator](src/cfl_data.py) and [solver settings](src/cfl_model.py). Earlier implementations and retry scripts are in [src/extra](src/extra/); run those with `PYTHONPATH=src`. Exploratory notebooks are in [notebooks](notebooks/).

## Saved results

[Part 2](results/part2/) contains the saved bounds and warm-start comparisons. [Part 3](results/part3/) contains the LP objectives, benchmark runs, node traces and scaling data. Use the 648 rows marked `attempt = original` in [benchmark_runs.csv](results/part3/benchmark_runs.csv) for comparisons across solver settings.

Check the saved results with `python -m unittest discover -s tests -v`.

### Report data

- **Part 1:** [Original report results](results/part1/part1_results.csv).
- **Part 2:** [Bounds and warm-start tables](results/part2/).
- **Part 3(a–e):** [Brianna’s benchmark CSV](results/part3/benchmark_runs.csv). Use the saved integer reference for (a) and the original runs for (b–e). For (d), plot incumbent and best bound against nodes using the three `S_r2_s201_CFL_*.csv` traces.
- **Part 3(f):** [Utku’s 60-second runs](results/part3/part3f_scaling.csv). Plot nodes and time against site count on log y-axes, with `enum_2m` on the nodes plot.
