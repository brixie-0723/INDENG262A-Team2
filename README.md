# Capacitated facility location

INDENG 262A · Team 2 · Fall 2026

We compare facility-location formulations and study how they affect bounds and solve times. Track C lets each site open with a small or large capacity module.

## Build the report

From the repository root, compile the three [report sources](report/) with TeX Live and latexmk. This renders the tables and figures with the submitted values.

```sh
mkdir -p build
(cd report && latexmk -pdf -halt-on-error -outdir=../build Part1.tex Part2.tex Part3.tex)
```

## Run the experiments

Use Python 3.10+ and a Gurobi license for the large instances. Install the dependencies with `python -m pip install -r requirements.txt`, then run the commands below from the repository root.

| Report section | Command |
|---|---|
| 1 · Formulations and node counts | `python Team2_Part1.py` |
| 2(c) · Lagrangian bounds | `python Team2_Part2_Submission.py c` |
| 2(d) · Shipment bounds and warm starts | `python Team2_Part2_Submission.py d --representative` (Track C); [base-model results](part2d_results.csv) and [large-instance Gurobi results](results/part2/part2d_L_gurobi.csv) |
| 2(e) · Capacity knapsack | `python Team2_Part2_Submission.py e --verify-milp` |
| 3(a) · LP gaps | `PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part a --families S L` |
| 3(b–e) · Branch-and-bound comparisons and traces | `python Team2_Part3.py --output build/benchmark` |
| 3(f) · Scaling | `PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part f --tl-f 60` |

The [Part 3 data](evidence/) include the LP objectives, branch-and-bound runs, three node traces, and scaling sweep. For the performance tables, use the 648 rows marked `attempt = original` in [benchmark_runs.csv](evidence/benchmark_runs.csv). Longer retries supplied integer reference values. Fresh runs can give different timings and node counts.

Check the saved results without running the solver:

```sh
python3 -m unittest discover -s tests -v
```
