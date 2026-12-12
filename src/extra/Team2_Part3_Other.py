# -*- coding: utf-8 -*-
"""Targeted rerun of ONLY incomplete or sleep-corrupted rows in part3_mip_runs.csv.

Usage (from project folder or Spyder %runfile):
    python rerun_missing_part3.py                      # 14 blank-z_ip (120s) + 4 sleep (30s) + 1 S root
    python rerun_missing_part3.py --tl-missing 180     # Give the 14 blank-z_ip runs 180s each
    python rerun_missing_part3.py --only-blank         # Rerun only the 14 blank-z_ip + 1 blank-t_first_inc
"""
import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import numpy as np

from cfl_data import family
from part3_lp_scaling import (
    BASE_DIR,
    OUT_DIR,
    heuristic_mip_start,
    solve_mip_instrumented,
    verify_cross_setting_consistency,
)

MODEL_FLAGS = {
    "CFL": (False, False),
    "CFL+": (True, False),
    "CFL-C": (False, True),
    "CFL-C+": (True, True),
}


def is_blank(val):
    return val is None or str(val).strip() == "" or str(val).strip().lower() == "nan"


def main():
    parser = argparse.ArgumentParser(description="Rerun only missing/corrupted Part 3 rows")
    parser.add_argument("--tl-missing", type=float, default=120.0,
                        help="Time limit (s) for the 14 blank-z_ip Family L runs (default: 120)")
    parser.add_argument("--tl-sleep", type=float, default=30.0,
                        help="Time limit (s) for the 4 Windows-sleep Family L runs (default: 30)")
    parser.add_argument("--only-blank", action="store_true",
                        help="Skip the 4 sleep-corrupted runs; rerun only blank-field rows")
    args = parser.parse_args()

    lic = BASE_DIR / "gurobi.lic"
    if lic.is_file():
        os.environ.setdefault("GRB_LICENSE_FILE", str(lic))

    mip_csv = OUT_DIR / "part3_mip_runs.csv"
    backup_csv = OUT_DIR / "part3_mip_runs_backup.csv"
    if not mip_csv.is_file():
        raise FileNotFoundError(f"Could not find {mip_csv}")

    shutil.copy2(mip_csv, backup_csv)
    print(f"Backed up original CSV to {backup_csv}")

    with mip_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    # Identify exact rows to rerun
    targets = []
    for idx, row in enumerate(rows):
        fam = row["family"]
        blank_zip = is_blank(row["z_ip"])
        blank_t1 = is_blank(row["t_first_inc"])
        sleep_glitch = (fam == "L" and not is_blank(row["time"]) and float(row["time"]) > 65.0)

        if blank_zip:
            targets.append((idx, "blank_z_ip", args.tl_missing))
        elif blank_t1:
            targets.append((idx, "blank_t_first_inc", 60.0 if fam == "S" else args.tl_missing))
        elif sleep_glitch and not args.only_blank:
            targets.append((idx, "sleep_glitch", args.tl_sleep))

    print(f"Found {len(targets)} target rows out of {len(rows)} total rows.\n")
    heur_cache = {}
    t_all = time.perf_counter()

    for k, (idx, reason, tl) in enumerate(targets, 1):
        row = rows[idx]
        fam = row["family"]
        seed = int(row["seed"])
        ratio = int(row["ratio"])
        model_name = row["model"]
        setting = row["setting"]
        plus, track_c = MODEL_FLAGS[model_name]
        z_lp = float(row["z_lp"])

        inst = family(fam, ratio=ratio, seed=seed)

        ms = None
        heur_obj, heur_time = np.nan, np.nan
        if setting == "mipstart":
            hkey = (fam, seed, ratio, track_c)
            if hkey not in heur_cache:
                heur_cache[hkey] = heuristic_mip_start(inst, track_c=track_c)
            ms = heur_cache[hkey]
            heur_obj, heur_time = ms[0], ms[3]

        need_log = setting in ("cuts2", "implied2")
        log_name = f"{fam}_s{seed}_r{ratio}_{model_name}_{setting}.log" if need_log else None

        print(f"({k:2d}/{len(targets)}) Rerunning [{fam} s={seed} r={ratio} {model_name:6s} {setting:10s}] "
              f"reason={reason}, TL={tl:g}s ...", flush=True)

        res = solve_mip_instrumented(
            inst, plus=plus, track_c=track_c, setting=setting,
            time_limit=tl, mip_start=ms, record_trace=False, log_name=log_name,
        )

        z_ip = res["z_ip"]
        z_root = res["z_root"]
        t_first = res["t_first_inc"]
        if not np.isfinite(t_first) and np.isfinite(z_ip):
            t_first = res["time"]

        root_gap = 100.0 * (z_ip - z_lp) / z_ip if np.isfinite(z_ip) and z_ip > 0 else np.nan
        if np.isfinite(z_ip) and np.isfinite(z_root) and (z_ip - z_lp) > 1e-6:
            gap_closed = 100.0 * (z_root - z_lp) / (z_ip - z_lp)
        else:
            gap_closed = np.nan

        if np.isfinite(z_ip):
            assert z_lp <= z_ip + 1e-3, f"LP > IP: {z_lp} vs {z_ip}"
        if np.isfinite(z_root) and np.isfinite(z_ip):
            assert z_root <= z_ip + 1e-2, f"z_root > IP: {z_root} vs {z_ip}"

        rows[idx] = dict(
            family=fam, seed=seed, ratio=ratio, model=model_name, setting=setting,
            z_lp=round(z_lp, 4),
            z_root=round(z_root, 4) if np.isfinite(z_root) else "",
            z_ip=round(z_ip, 4) if np.isfinite(z_ip) else "",
            best_bound=round(res["best_bound"], 4) if np.isfinite(res["best_bound"]) else "",
            mip_gap_pct=round(res["mip_gap_pct"], 4) if np.isfinite(res["mip_gap_pct"]) else "",
            root_gap_pct=round(root_gap, 4) if np.isfinite(root_gap) else "",
            gap_closed_pct=round(gap_closed, 2) if np.isfinite(gap_closed) else "",
            nodes=int(res["nodes"]),
            time=round(res["time"], 4),
            t_first_inc=round(t_first, 4) if np.isfinite(t_first) else "",
            heur_obj=round(heur_obj, 4) if np.isfinite(heur_obj) else "",
            heur_time=round(heur_time, 4) if np.isfinite(heur_time) else "",
            status=res["status"],
            optimal=res["optimal"],
            feasible_ok=res["feasible_ok"],
            cuts_json=res["cuts_json"],
        )

        # Save after every single row so progress is never lost
        with mip_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        print(f"    -> z_ip={rows[idx]['z_ip']} bd={rows[idx]['best_bound']} "
              f"nodes={rows[idx]['nodes']} t={rows[idx]['time']}s opt={rows[idx]['optimal']}", flush=True)

    verify_cross_setting_consistency(mip_csv)
    still_blank = sum(1 for r in rows if is_blank(r["z_ip"]))
    print(f"\nFinished {len(targets)} reruns in {time.perf_counter() - t_all:.1f}s. Remaining blank z_ip: {still_blank}.")


if __name__ == "__main__":
    main()