"""Part II(d), Track C. Run alongside the original team scripts.

python Team2_Part2d.py                   # both families, all 18 instances
python Team2_Part2d.py --representative  # the two instances in the report
"""
import argparse
import csv
from itertools import product
import os
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

from cfl_data import family
from cfl_model import solve
from Team2_Part1 import build_cfl, build_cfl_track_c
from Team2_Part2 import subgradient_method


def capped_dual_optimum(inst):
    """Optimize over the one-site hulls with customer demand restored.

    Each physical site has two copies, one per module. Each copy has its
    own capacity and shipment links. Their opening fractions sum to at most one.
    """
    sites = inst["I"]
    count = len(sites)
    copies = [(i, mode) for mode in (0, 1) for i in sites]
    split = {
        "I": list(range(len(copies))),
        "J": inst["J"],
        "d": inst["d"],
        "f": [inst[("f", "f2")[mode]][i] for i, mode in copies],
        "q": [inst[("q", "q2")[mode]][i] for i, mode in copies],
        "c": {(k, j): inst["c"][i, j] for k, (i, _) in enumerate(copies) for j in inst["J"]},
    }
    hull = build_cfl(split, plus=True, relax=True)
    hull.one_module = pyo.Constraint(
        range(count), rule=lambda model, k: model.y[k] + model.y[count + k] <= 1
    )
    return solve(hull)[0]


def run_instance(fam, seed, ratio):
    inst = family(fam, ratio=ratio, seed=seed)
    ordinary_lp = solve(build_cfl_track_c(inst, relax=True))[0]
    strengthened = build_cfl_track_c(inst, plus=True, relax=True)
    lp_plus = solve(strengthened)[0]
    prices = np.array([strengthened.dual[strengthened.demand[j]] for j in inst["J"]])
    row = dict(family=fam, seed=seed, ratio=ratio, model="Track C",
               lp=ordinary_lp, lp_plus=lp_plus, uncapped_dual_optimum=ordinary_lp,
               capped_dual_optimum=capped_dual_optimum(inst))

    for label, capped in (("capped", True), ("uncapped", False)):
        best, _, _, _ = subgradient_method(
            inst, track_c=True, use_d_bound=capped, max_iter=1800 if fam == "S" else 1000
        )
        warm_best, first, norm, _ = subgradient_method(
            inst, track_c=True, use_d_bound=capped, lam0=prices, max_iter=150
        )
        row.update({
            label + "_cold_best": best,
            label + "_warm_initial": first,
            label + "_warm_best": warm_best,
            label + "_warm_initial_g_norm": norm,
        })
        assert max(best, first, warm_best) <= row[label + "_dual_optimum"] + 1e-4
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representative", action="store_true", help="run only S/201/2 and L/203/8")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    license_file = directory / "gurobi.lic"
    if license_file.is_file():
        os.environ.setdefault("GRB_LICENSE_FILE", str(license_file))
    cases = (("S", 201, 2), ("L", 203, 8)) if args.representative else product(
        ("S", "L"), (201, 202, 203), (2, 4, 8)
    )
    rows = []
    for fam, seed, ratio in cases:
        rows.append(run_instance(fam, seed, ratio))
        print(f"Completed {fam}, seed {seed}, ratio {ratio}", flush=True)
    filename = "Team2_Part2d_representative.csv" if args.representative else "Team2_Part2d_results.csv"
    with (directory / filename).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {directory / filename}")


if __name__ == "__main__":
    main()
