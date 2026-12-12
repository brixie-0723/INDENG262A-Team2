# Capacitated facility location · Team 2

INDENG 262A group project, Fall 2026. We compare the base facility-location model and its strengthened formulation with a modular-capacity extension (Track C). All three parts use seeds 201–203 and capacity ratios 2, 4 and 8. Family S has 20 sites and 80 customers. Family L has 100 sites and 500 customers.

## Start here

| To find | Open |
|---|---|
| Submitted table values, figures and discussion | [Part 1](report/Part1.tex), [Part 2](report/Part2.tex), [Part 3](report/Part3.tex) |
| Instance generator and model formulations | [Generator](cfl_data.py), [solver settings](cfl_model.py), [Pyomo formulations](Team2_Part1.py) |
| Subgradient and knapsack experiments | [Part 2 runner](Team2_Part2_Submission.py), [saved Part 2 runs](results/part2/) |
| Branch-and-bound experiments | [Part 3 runner](Team2_Part3.py), [saved observations and traces](evidence/) |
| Additional team implementations and runs | [Supplementary material](supplementary/) |

## Reproduce the submitted tables and figures

The three LaTeX sources contain the submitted numerical tables and plot coordinates. From the repository root, build all three documents with a TeX Live installation that includes latexmk and PGFPlots:

```sh
mkdir -p build
cd report
for part in Part1 Part2 Part3; do
    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build "$part.tex" || exit 1
done
```

The resulting PDFs are in `build/`. To check the archived numerical results, run the following from the repository root. It uses the Python standard library and does not require a solver license.

```sh
python3 -m unittest discover -s tests -v
```

## Run the experiments

Use Python 3.10 or newer. For the large instances, configure your own Gurobi license. The Part 1 table records Gurobi 14.0.0. Wall times, node counts, time-limited incumbents and alternate optimal LP duals can vary across versions and machines.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p build
```

Run the following commands from the repository root.

| Report output | Command and data |
|---|---|
| Part 1, small-instance LP/IP values and nodes | `python Team2_Part1.py > build/part1.txt`. The script prints one row per seed and ratio and checks feasibility of the returned integer solutions. |
| Part 2(c), LP and Lagrangian bounds | `python Team2_Part2_Submission.py c > build/part2c.txt`. The report uses S/201/2 and L/203/8. |
| Part 2(d), retained/removed shipment bounds and warm starts | `python Team2_Part2_Submission.py d --representative` writes the two Track C comparisons. The base-model results are in [the full sweep](part2d_results.csv) and [the large-instance Gurobi comparisons](results/part2/part2d_L_gurobi.csv). `run_part2d.py` is the earlier full-sweep runner using SciPy for family L; it writes to `part2d_results.csv`. |
| Part 2(e), aggregate capacity constraint | `python Team2_Part2_Submission.py e --verify-milp --output build/part2e.csv` evaluates the four representative cases and cross-checks the knapsack subproblem. |
| Part 3(a), 72 LP objectives | `PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part a --families S L`. This also solves baseline MIPs. For the reported gaps, compare [the LP values](evidence/part3a_lp.csv) with the matching integer references in [the benchmark](evidence/benchmark_runs.csv). |
| Part 3(b)–(e), settings and appendix tables | `python Team2_Part3.py --output build/benchmark`. The runner reads the cached LP values in `part2d_results.csv` and writes one row per case and setting. For the reported comparisons select `attempt = original` in the archived benchmark; the 648 original rows cover two families, three seeds, three ratios, four formulations and nine settings. |
| Part 3(d), incumbent and bound figure | The benchmark records the three [callback CSVs](evidence/) for family S, seed 201, ratio 2, CFL. Plot `incumbent` and `best_bound` against `nodes` as step curves. |
| Part 3(e), cuts | Filter original rows to `baseline`, `all_cuts` and `implied_cuts`. The report uses `root_bound`, `fraction_closed`, `nodes`, `seconds` and `cut_classes`. |
| Part 3(f), scaling table and figure | `PYTHONPATH=. python supplementary/pyomo/Team2_Part3.py --part f --tl-f 60`. The runner fixes seed 201 and ratio 4, uses five customers per site, and writes the CSV and plots under `supplementary/pyomo/part3_outputs/`. The [reported sweep](evidence/part3f_scaling.csv) includes three timeouts. |

Part 3(a) averages seed-specific gaps. Parts (b)–(d) report medians; first-incumbent times use only recorded observations. Node-count comparisons described as completed pairs require both settings to reach optimality. Additional attempts establish integer references. The helper `python retry_part3.py build/benchmark/results.csv --output build/retries` handles initial missing-gap retries and reference searches. The original experiment also used targeted longer budgets, recorded in the benchmark CSV. The default benchmark commands run new experiments; use the archived observations for the historical timings.

## Supplementary code

The `supplementary/pyomo/` folder contains the independent LP and scaling runner and its targeted rerun script. The `supplementary/notebooks/` folder contains the base and Track C notebooks, staged retry notebooks, their model helpers and exported CSVs. `supplementary/part2/` contains the exploratory Part 2 notebook. The notebooks can be viewed directly on GitHub; their optional interactive workflows use Jupyter, pandas or Google Colab. The additional large-instance CSV in `supplementary/large_runs/` is provided as recorded data. Its generating script was not present in the supplied project.

The report sources contain the team's contribution and tool acknowledgments. This repository starts with an import of the supplied project files; the folders provided for the import did not include earlier Git history.
