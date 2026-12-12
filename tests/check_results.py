"""Check the recorded results used for Part 3. Run with python check_results.py."""

import csv
import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from part3 import MODELS, RUNS


def read(name):
    with (ROOT / "results/part3" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def case(row):
    return (
        row["family"],
        row["seed"],
        row["ratio"],
        row.get("model", row.get("formulation")),
    )


def check():
    rows = read("benchmark_runs.csv")
    original = [row for row in rows if row["attempt"] == "original"]
    cases = set(product("SL", ("201", "202", "203"), ("2", "4", "8"), MODELS))
    assert len(original) == 648
    assert {(*case(row), row["run"]) for row in original} == {
        (*key, setting) for key in cases for setting in RUNS
    }
    lp = {case(row): float(row["z_lp"]) for row in read("part3a_lp.csv")}
    assert lp.keys() == cases
    for row in rows:
        params = json.loads(row["parameters"])
        params.pop("TimeLimit", None)
        params.pop("LogToConsole", None)
        assert params == (
            {"Presolve": 0, "Cuts": 0, "Heuristics": 0} | RUNS[row["run"]]
        )
        ref = float(row["ip_reference"])
        assert abs(float(row["lp_bound"]) - lp[case(row)]) < 0.01
        for field in ("lp_bound", "best_bound"):
            if row[field]:
                assert float(row[field]) <= ref + 0.01
        if row["incumbent"]:
            assert float(row["incumbent"]) >= ref - 0.01
        if row["status"] == "OPTIMAL":
            assert abs(float(row["incumbent"]) - ref) < 0.01
    scaling = read("part3f_scaling.csv")
    assert len(scaling) == 20
    assert {(int(r["m"]), r["model"]) for r in scaling} == set(
        product(range(20, 101, 20), MODELS)
    )
    for row in scaling:
        assert int(row["n"]) == 5 * int(row["m"])
        assert float(row["ratio"]) == 4 and int(row["seed"]) == 201
    for setting in ("baseline", "focus_bound", "focus_feasible"):
        trace = read(f"S_r2_s201_CFL_{setting}.csv")
        run = next(
            row
            for row in original
            if case(row) == ("S", "201", "2", "CFL") and row["run"] == setting
        )
        for field in ("nodes", "incumbent", "best_bound"):
            assert abs(float(trace[-1][field]) - float(run[field])) < 0.01, (
                setting,
                field,
            )
    print(
        "Verified 72 LP objectives, 648 original settings, saved bounds and 20 scaling cases."
    )


if __name__ == "__main__":
    check()
