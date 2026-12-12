"""Team 2, Part 3. Run with --help for the benchmark and scaling options."""
import argparse
import csv
from contextlib import contextmanager
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

from cfl_data import family, generate

# Each variant starts from GUROBI_SETTINGS and a fresh copy of the same IP.
RUNS = {
    "baseline": {}, "heuristics": {"Heuristics": 0.05},
    "most_fractional": {"VarBranch": 2}, "strong_branching": {"VarBranch": 3},
    "mip_start": {}, "focus_feasible": {"MIPFocus": 1},
    "focus_bound": {"MIPFocus": 3}, "all_cuts": {"Cuts": 2},
    "implied_cuts": {"ImpliedCuts": 2},
}
MODELS = ("CFL", "CFL+", "CFL-C", "CFL-C+")


def greedy_start(inst, model, track_c):
    """Open cheapest modules per unit of capacity until demand is covered,
    then ship to each customer from its cheapest remaining suppliers."""
    sites, customers = inst["I"], inst["J"]
    q = inst["q2" if track_c else "q"]
    f = inst["f2" if track_c else "f"]
    remaining = dict.fromkeys(sites, 0)
    needed = sum(inst["d"])
    for i in sorted(sites, key=lambda i: f[i] / q[i]):
        remaining[i] = q[i]
        needed -= q[i]
        if needed <= 0:
            break
    if needed > 0:
        raise ValueError("Insufficient capacity for MIP start")
    # The caller initializes every other variable (including small modules) to zero.
    opening = model.y2 if track_c else model.y
    values = [(opening[i], 1) for i in sites if remaining[i]]
    for j in customers:
        demand = inst["d"][j]
        for i in sorted(sites, key=lambda i: inst["c"][i, j]):
            flow = min(demand, remaining[i])
            if flow:
                values.append((model.x[i, j], flow))
                remaining[i] -= flow
                demand -= flow
            if demand == 0:
                break
    return values


def finite(value):
    # Gurobi's finite infinity sentinel is 1e100.
    return value if abs(value) < 1e100 else None


def log_summary(path, has_start):
    """Read the reported cut counts and Gurobi's response to the heuristic start."""
    cuts = []
    start_status = "unconfirmed" if has_start else ""
    in_cuts = False
    with path.open() as stream:
        for line in stream:
            if in_cuts:
                if re.fullmatch(r"\s+[^:]+:\s*\d+\s*", line):
                    cuts.append(line.strip())
                    continue
                in_cuts = False
            if line.strip() == "Cutting planes:":
                in_cuts = True
            elif has_start and "Loaded user MIP start" in line:
                start_status = "loaded"
            elif has_start and "User MIP start did not produce a new incumbent" in line:
                start_status = "no new incumbent"
    return {"cut_classes": ", ".join(cuts), "mip_start_status": start_status}


def run_mip(ip, gp, settings, log, start, trace):
    cb = gp.GRB.Callback
    first = root = root_incumbent = incumbent = None
    left_root = False
    history = []

    def observe(m, where):
        nonlocal first, root, root_incumbent, incumbent, left_root
        if where == cb.MIPNODE:
            nodes = m.cbGet(cb.MIPNODE_NODCNT)
            if nodes == 0 and m.cbGet(cb.MIPNODE_STATUS) == gp.GRB.OPTIMAL:
                root = finite(m.cbGet(cb.MIPNODE_OBJBND))
            left_root |= nodes > 0
            return
        if where == cb.MIPSOL:
            value = m.cbGet(cb.MIPSOL_OBJ)
            if incumbent is None or value < incumbent:
                incumbent = value
            if first is None:
                first = m.cbGet(cb.RUNTIME)
            nodes = m.cbGet(cb.MIPSOL_NODCNT)
            if nodes == 0:
                root_incumbent = incumbent
            bound = finite(m.cbGet(cb.MIPSOL_OBJBND))
        elif where == cb.MIP:
            nodes = m.cbGet(cb.MIP_NODCNT)
            bound = finite(m.cbGet(cb.MIP_OBJBND))
        else:
            return
        left_root |= nodes > 0
        if trace and (not history or history[-1][1:] != (incumbent, bound)):
            history.append((nodes, incumbent, bound))

    with ip.copy() as m:
        for key, value in settings.items():
            m.setParam(key, value)
        m.Params.LogFile = str(log)
        if start is not None:
            variables = m.getVars()
            m.setAttr("Start", variables, [start.get(v.VarName, 0) for v in variables])
        m.optimize(observe)
        best = m.ObjVal if m.SolCount else None
        bound = finite(m.ObjBound)
        optimal = m.Status == gp.GRB.OPTIMAL
        if best is not None and (m.ConstrVio > m.Params.FeasibilityTol + 1e-8
                                 or m.BoundVio > m.Params.FeasibilityTol + 1e-8
                                 or m.IntVio > m.Params.IntFeasTol + 1e-8):
            raise ValueError(f"Incumbent feasibility check failed: {log}")
        if optimal and m.NodeCount <= 1:
            root_incumbent = best
            root = finite(m.ObjBoundC)
        elif not left_root and not optimal:
            root = None  # Time limit during root processing.
        if trace:
            history.append((m.NodeCount, best, bound))
        row = dict(status={gp.GRB.OPTIMAL: "OPTIMAL", gp.GRB.TIME_LIMIT: "TIME_LIMIT"}.get(
            m.Status, str(m.Status)), incumbent=best, best_bound=bound, root_bound=root,
            root_incumbent=root_incumbent,
            root_incumbent_gap=(root_incumbent - root) / abs(root_incumbent)
            if root_incumbent and root is not None else None,
            nodes=m.NodeCount, seconds=m.Runtime, first_incumbent_seconds=first,
            final_gap=m.MIPGap if best is not None else None)
    row.update(log_summary(log, start is not None))
    return row, history


def plot_trace(history, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    for column, label in [(1, "Incumbent"), (2, "Best bound")]:
        points = [(r[0], r[column]) for r in history if r[column] is not None]
        if points:
            x, y = zip(*points)
            ax.step(x, y, where="post", label=label)
    ax.set(xlabel="Nodes explored", ylabel="Objective", title=path.stem)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_rows(path, rows):
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, path)


@contextmanager
def exported_model(model):
    """Keep the native model and Pyomo variable names together for MIP starts."""
    import gurobipy as gp
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "problem.lp")
        _, sid = model.write(path, io_options={"symbolic_solver_labels": True})
        with gp.read(path) as ip:
            yield ip, model.solutions.symbol_map[sid]


def saved_lp_bounds():
    path = Path(__file__).resolve().parents[1] / "results/part2/part2d_results.csv"
    bounds = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            case = (row["family"], int(row["ratio"]), int(row["seed"]))
            weak = {"Base": "CFL", "Track C": "CFL-C"}[row["model"]]
            for form, column in ((weak, "lp"), (weak + "+", "lp_plus")):
                key = (*case, form)
                value = float(row[column])
                if key in bounds or not math.isfinite(value):
                    raise ValueError(f"Duplicate or invalid LP bound for {key} in {path}")
                bounds[key] = value
    return bounds


def benchmark_case(inst, formulation, runs, tag, output, settings, z_lp, representative):
    import gurobipy as gp
    from part1 import build_cfl, build_cfl_track_c
    track_c = "-C" in formulation
    build = build_cfl_track_c if track_c else build_cfl
    model = build(inst, plus=formulation.endswith("+"))
    with exported_model(model) as (ip, symbols):
        for run in runs:
            prefix = output / f"{tag}_{formulation}_{run}"
            print(prefix.name, flush=True)
            start = None
            if run == "mip_start":
                start = {symbols.getSymbol(var): value
                         for var, value in greedy_start(inst, model, track_c)}
            trace = representative and run in ("baseline", "focus_feasible", "focus_bound")
            params = {**settings, **RUNS[run]}
            row, history = run_mip(ip, gp, params, prefix.with_suffix(".log"), start, trace)
            if trace:
                write_rows(prefix.with_suffix(".csv"), [
                    dict(nodes=n, incumbent=u, best_bound=b) for n, u, b in history])
                plot_trace(history, prefix.with_suffix(".png"))
            yield dict(formulation=formulation, run=run, parameters=json.dumps(params),
                       lp_status="saved" if z_lp is not None else None, lp_bound=z_lp, **row)


def add_gaps(rows):
    # Weak and strong have the same integer feasible set. Share the best
    # solver-certified reference within a track, including for time-limited runs.
    for track_c in (False, True):
        group = [r for r in rows if ("-C" in r["formulation"]) == track_c]
        ref = min((r["incumbent"] for r in group if r["status"] == "OPTIMAL"), default=None)
        lp_bounds = {r["formulation"]: r["lp_bound"] for r in group if r["lp_bound"] is not None}
        weak = "CFL-C" if track_c else "CFL"
        if weak in lp_bounds and weak + "+" in lp_bounds:
            if lp_bounds[weak] > lp_bounds[weak + "+"] + 1e-5:
                raise ValueError(f"Strengthening reduced the LP bound: {lp_bounds}")
        for r in group:
            lp, root = r["lp_bound"], r["root_bound"]
            r.update(ip_reference=ref, integrality_gap=None, root_gap=None, fraction_closed=None)
            if ref is None:
                continue
            # Gurobi OPTIMAL is subject to its relative/absolute MIP tolerances.
            tol = max(1e-5, abs(ref) * 1.01e-4)
            if any(v is not None and v > ref + tol for v in (lp, root, r["best_bound"])):
                raise ValueError(f"Lower bound exceeds IP reference: {r}")
            if r["status"] == "OPTIMAL" and r["incumbent"] > ref + tol:
                raise ValueError(f"Optimal objectives disagree: {r}")
            if lp is not None:
                r["integrality_gap"] = (ref - lp) / ref
            if root is not None:
                r["root_gap"] = (ref - root) / ref
                if lp is not None and ref - lp > 1e-6:
                    r["fraction_closed"] = (root - lp) / (ref - lp)


def plot_scaling(rows, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for form in MODELS:
        group = [r for r in rows if r["formulation"] == form]
        for ax, field in zip(axes, ("nodes", "seconds")):
            ax.plot([r["sites"] for r in group], [r[field] or math.nan for r in group],
                    marker="o", label=form)
    sizes = sorted({r["sites"] for r in rows})
    axes[0].plot(sizes, [2**m for m in sizes], "--", label="Enumeration (2^m)")
    for ax, label in zip(axes, ("Nodes explored", "Solver time (s)")):
        ax.set(xlabel="Sites", ylabel=label, yscale="log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "scaling.png")
    plt.close(fig)


def read_checkpoint(path):
    numeric = {"lp_bound", "incumbent", "best_bound", "root_bound", "root_incumbent",
               "root_incumbent_gap", "nodes", "seconds", "first_incumbent_seconds",
               "final_gap", "ip_reference", "integrality_gap", "root_gap", "fraction_closed"}
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in numeric:
            row[field] = float(row[field]) if row[field] else None
        for field in ("sites", "customers", "ratio", "seed"):
            row[field] = int(row[field])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", choices=("all", "variants", *RUNS), default="all")
    parser.add_argument("--time-limit", type=float, help="Seconds per solve (benchmark default: 30, scaling: 300)")
    parser.add_argument("--output", type=Path, help="New results directory")
    parser.add_argument("--resume", action="store_true", help="Skip runs saved in the output directory")
    parser.add_argument("--scaling", action="store_true", help="Run Part 3(f) at ratio 4, seed 201")
    parser.add_argument("--plan", action="store_true", help="List cases without importing a solver")
    args = parser.parse_args()
    if args.scaling and args.runs not in ("all", "baseline"):
        parser.error("Scaling uses the baseline settings.")
    if args.time_limit is not None and not (math.isfinite(args.time_limit) and args.time_limit > 0):
        parser.error("The time limit must be positive and finite.")
    if args.scaling:
        cases = [("scaling", 4, 201, m) for m in (20, 40, 60, 80, 100)]
        runs = ["baseline"]
    else:
        cases = list(product(("S", "L"), (2, 4, 8), (201, 202, 203), (None,)))
        runs = list(RUNS)
        if args.runs == "variants":
            runs.remove("baseline")
        elif args.runs != "all":
            runs = [args.runs]
    bounds = {} if args.scaling else saved_lp_bounds()
    for (fam, ratio, seed, _), form in product(cases, MODELS):
        if not args.scaling and (fam, ratio, seed, form) not in bounds:
            parser.error(f"Missing saved LP bound for {fam}, ratio {ratio}, seed {seed}, {form}")
    output = args.output or Path("part3_scaling" if args.scaling else "part3_results")
    checkpoint = output / "results.csv"
    all_rows = read_checkpoint(checkpoint) if args.resume else []
    def case_key(row):
        return (row["family"], row["ratio"], row["seed"], row["sites"])

    saved = {(*case_key(row), row["formulation"], row["run"]) for row in all_rows}
    if len(saved) != len(all_rows):
        parser.error("Duplicate run in results.csv")
    def pending(case, form):
        fam, ratio, seed, m = case
        sites = m or {"S": 20, "L": 100}[fam]
        return [run for run in runs if (fam, ratio, seed, sites, form, run) not in saved]

    if args.plan:
        count = 0
        for case, form in product(cases, MODELS):
            todo = pending(case, form)
            if todo:
                print(*case, form, ", ".join(todo))
                count += len(todo)
        print(f"{count} MIP runs; 0 separate LP solves")
        return

    license_path = Path(__file__).resolve().with_name("gurobi.lic")
    if license_path.is_file():
        os.environ.setdefault("GRB_LICENSE_FILE", str(license_path))
    from cfl_model import GUROBI_SETTINGS
    settings = {**GUROBI_SETTINGS, "LogToConsole": 0}
    settings["TimeLimit"] = args.time_limit or (300 if args.scaling else 30)
    output.mkdir(parents=True, exist_ok=args.resume)
    for fam, ratio, seed, m in cases:
        inst = generate(m, 5*m, ratio, seed) if args.scaling else family(fam, ratio, seed)
        tag = f"{fam}{m or ''}_r{ratio}_s{seed}"
        case_rows = [row for row in all_rows if case_key(row) == (fam, ratio, seed, len(inst["I"]))]
        metadata = dict(family=fam, sites=len(inst["I"]), customers=len(inst["J"]),
                        ratio=ratio, seed=seed)
        for form in MODELS:
            todo = pending((fam, ratio, seed, m), form)
            if not todo:
                continue
            rows = benchmark_case(inst, form, todo, tag, output, settings,
                                  bounds.get((fam, ratio, seed, form)),
                                  (fam, ratio, seed, form) == ("S", 2, 201, "CFL"))
            for row in rows:
                result = {**metadata, **row}
                case_rows.append(result)
                all_rows.append(result)
                add_gaps(case_rows)
                write_rows(checkpoint, all_rows)
    if args.scaling:
        plot_scaling(all_rows, output)


if __name__ == "__main__":
    main()
