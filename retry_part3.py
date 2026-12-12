"""Retry missing Part 3 final gaps and solve one reference per missing track."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import Team2_Part3 as bench
from cfl_model import GUROBI_SETTINGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("part3_retries_project"))
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    rows = bench.read_checkpoint(args.source)
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["ratio"], row["seed"], "-C" in row["formulation"]].append(row)

    jobs = []
    for (fam, ratio, seed, track), group in groups.items():
        if all(row["ip_reference"] is None for row in group):
            form = "CFL-C+" if track else "CFL+"
            jobs.append((next(row for row in group if row["formulation"] == form and row["run"] == "baseline"), "reference"))
        jobs.extend((row, "retry") for row in group if row["final_gap"] is None)
    print(f'{len(jobs)} solves: {sum(kind == "reference" for _, kind in jobs)} reference searches '
          f'and {sum(kind == "retry" for _, kind in jobs)} missing-gap retries.', flush=True)
    if args.plan:
        return

    license_path = Path(__file__).with_name("gurobi.lic").resolve()
    if license_path.exists():
        os.environ.setdefault("GRB_LICENSE_FILE", str(license_path))
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "retry_results.csv"
    merged = args.output / "results_with_retries.csv"
    if args.source.resolve() in (checkpoint.resolve(), merged.resolve()):
        parser.error("Use the original results.csv as input.")
    saved = bench.read_checkpoint(checkpoint) if checkpoint.exists() else []

    def key(row):
        return tuple(row[k] for k in ("family", "ratio", "seed", "formulation", "run"))

    def settings(run, seconds):
        return {**GUROBI_SETTINGS, "LogToConsole": 0, "TimeLimit": seconds, **bench.RUNS[run]}

    done = set()
    for row in saved:
        label = row["run"]
        run = "baseline" if label == "reference_baseline" else label.removesuffix("_retry")
        if (run not in bench.RUNS or json.loads(row["parameters"]) !=
                settings(run, 300 if label == "reference_baseline" else 60)
                or (bool(row["mip_start_status"]) != (run == "mip_start"))):
            parser.error("Checkpoint uses different solver settings. Use a fresh --output directory.")
        done.add(key(row))
    for original, kind in jobs:
        fam, ratio, seed, form, run = key(original)
        label = "reference_baseline" if kind == "reference" else run + "_retry"
        if (fam, ratio, seed, form, label) in done:
            continue
        track = "-C" in form
        inst = bench.family(fam, ratio, seed)
        tag = f"{fam}_r{ratio}_s{seed}_{kind}"
        metrics, = bench.benchmark_case(inst, form, [run], tag, args.output,
                                        settings(run, 300 if kind == "reference" else 60),
                                        original["lp_bound"], False)
        record = dict(original)
        record.update(metrics)
        record["run"] = label
        saved.append(record)
        group = groups[fam, ratio, seed, track]
        bench.add_gaps(group + [r for r in saved if (r["family"], r["ratio"], r["seed"],
                                                     "-C" in r["formulation"]) == (fam, ratio, seed, track)])
        bench.write_rows(checkpoint, saved)

    # Recalculate reference-derived columns using original and retry evidence together.
    for (fam, ratio, seed, track), group in groups.items():
        extra = [r for r in saved if (r["family"], r["ratio"], r["seed"],
                                       "-C" in r["formulation"]) == (fam, ratio, seed, track)]
        bench.add_gaps(group + extra)
    if saved:
        bench.write_rows(checkpoint, saved)
    bench.write_rows(merged, rows)
    print(merged.resolve())


if __name__ == "__main__":
    main()
