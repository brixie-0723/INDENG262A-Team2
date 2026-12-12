# -*- coding: utf-8 -*-
"""IEOR 262A Group Project - Team 2, Part 3
LP gaps, branch and bound, branching/node selection, cut generation, and scaling.

Examples:
    python src/part3_lp_scaling.py --families S --part all          # Fast full test on Family S (~2 min)
    python src/part3_lp_scaling.py --families L --part b --tl-l 60  # Run Part 3(b) on Family L
    python src/part3_lp_scaling.py --part f --tl-f 60               # Run Part 3(f) scaling + plot
    python src/part3_lp_scaling.py --part all --families S L        # Full suite (auto-resumes CSVs)
"""
import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from cfl_data import family, generate
from cfl_model import GUROBI_SETTINGS
from part1 import build_cfl, build_cfl_track_c, check_feasibility

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "part3_outputs"
LOG_DIR = OUT_DIR / "logs"

SEEDS = (201, 202, 203)
RATIOS = (2, 4, 8)
MODELS = (
    ("CFL", False, False),
    ("CFL+", True, False),
    ("CFL-C", False, True),
    ("CFL-C+", True, True),
)

# The 9 Gurobi parameter settings specified in Part 3 (baseline + 8 single changes)
SETTINGS = {
    "baseline": {},
    "heuristics": {"Heuristics": 0.05},
    "varbranch2": {"VarBranch": 2},
    "varbranch3": {"VarBranch": 3},
    "mipstart": {},  # Baseline settings + custom heuristic MIP start
    "mipfocus1": {"MIPFocus": 1},
    "mipfocus3": {"MIPFocus": 3},
    "cuts2": {"Cuts": 2},
    "implied2": {"Cuts": 0, "ImpliedCuts": 2},
}


# ---------------------------------------------------------------------------
# Custom Primal Heuristic for Part 3(c) MIP Start
# ---------------------------------------------------------------------------
def _solve_transport_lp(inst, open_sites, caps):
    k = len(open_sites)
    J = inst["J"]
    n = len(J)
    d = np.asarray(inst["d"], dtype=float)
    C = np.asarray([[inst["c"][i, j] for j in J] for i in open_sites], dtype=float)
    num_vars = k * n
    r_eq = np.repeat(np.arange(n), k)
    c_eq = np.array([r * n + j for j in range(n) for r in range(k)])
    A_eq = csc_matrix((np.ones(num_vars), (r_eq, c_eq)), shape=(n, num_vars))
    r_ub = np.repeat(np.arange(k), n)
    c_ub = np.arange(num_vars)
    A_ub = csc_matrix((np.ones(num_vars), (r_ub, c_ub)), shape=(k, num_vars))
    res = linprog(
        C.ravel(), A_ub=A_ub, b_ub=np.asarray(caps, dtype=float),
        A_eq=A_eq, b_eq=d, bounds=(0, None), method="highs",
    )
    if not res.success:
        return np.inf, None
    return float(res.fun), res.x.reshape(k, n)


def heuristic_mip_start(inst, track_c=False):
    """Greedy add + local add/drop/downgrade + exact transportation LP."""
    t0 = time.perf_counter()
    I, J = inst["I"], inst["J"]
    m, n = len(I), len(J)
    f = np.asarray(inst["f"], dtype=float)
    q = np.asarray(inst["q"], dtype=float)
    d = np.asarray(inst["d"], dtype=float)
    D = float(np.sum(d))
    C = np.asarray([[inst["c"][i, j] for j in J] for i in I], dtype=float)
    f2 = np.asarray(inst["f2"], dtype=float) if track_c else None
    q2 = np.asarray(inst["q2"], dtype=float) if track_c else None

    def eval_mode(mode):
        open_idx = np.where(mode > 0)[0]
        if len(open_idx) == 0:
            return np.inf, None
        caps = np.where(mode[open_idx] == 1, q[open_idx], q2[open_idx] if track_c else q[open_idx])
        if float(np.sum(caps)) < D - 1e-9:
            return np.inf, None
        fixed = float(np.sum(np.where(mode[open_idx] == 1, f[open_idx], f2[open_idx] if track_c else f[open_idx])))
        ship_cost, X_sub = _solve_transport_lp(inst, open_idx, caps)
        return fixed + ship_cost, X_sub

    mode = np.zeros(m, dtype=int)
    rem_d = d.copy()
    tot_cap = 0.0
    cust_order = np.argsort(C, axis=1)

    # 1. Greedy construction
    while tot_cap < D - 1e-9:
        best_score, best_action = np.inf, None
        rem_total = float(np.sum(rem_d))
        for i in range(m):
            if mode[i] != 0:
                continue
            opts = [(1, f[i], q[i])] + ([(2, f2[i], q2[i])] if track_c else [])
            for opt, fi, qi in opts:
                target_fill = min(qi, max(rem_total, 1.0))
                filled, ship = 0.0, 0.0
                for j in cust_order[i]:
                    avail = rem_d[j] if rem_total > 1e-9 else d[j]
                    if avail > 1e-9:
                        take = min(avail, target_fill - filled)
                        ship += take * C[i, j]
                        filled += take
                        if filled >= target_fill - 1e-9:
                            break
                score = fi / min(qi, D) + ship / max(filled, 1.0)
                if score < best_score:
                    best_score, best_action = score, (i, opt, qi)
        i_star, opt_star, qi_star = best_action
        mode[i_star] = opt_star
        tot_cap += qi_star
        cap_left = qi_star
        for j in cust_order[i_star]:
            if rem_d[j] > 1e-9 and cap_left > 1e-9:
                take = min(rem_d[j], cap_left)
                rem_d[j] -= take
                cap_left -= take

    best_obj, best_X = eval_mode(mode)

    # 2. Local add (up to 3 rounds)
    for _ in range(3):
        improved = False
        open_idx = np.where(mode > 0)[0]
        closed_idx = np.where(mode == 0)[0]
        if len(closed_idx) == 0:
            break
        min_c = np.min(C[open_idx], axis=0)
        savings = np.sum(d[None, :] * np.maximum(0.0, min_c[None, :] - C[closed_idx]), axis=1)
        cand_order = closed_idx[np.argsort(-(savings - f[closed_idx]))[:5]]
        for i in cand_order:
            for opt in ([1, 2] if track_c else [1]):
                trial = mode.copy()
                trial[i] = opt
                val, X_sub = eval_mode(trial)
                if val < best_obj - 1e-4:
                    mode, best_obj, best_X = trial, val, X_sub
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    # 3. Local drop / downgrade
    improved = True
    while improved:
        improved = False
        for i in np.where(mode > 0)[0]:
            for new_opt in ([0, 1] if (track_c and mode[i] == 2) else [0]):
                trial = mode.copy()
                trial[i] = new_opt
                val, X_sub = eval_mode(trial)
                if val < best_obj - 1e-4:
                    mode, best_obj, best_X = trial, val, X_sub
                    improved = True
                    break
            if improved:
                break

    X_full = np.zeros((m, n))
    X_full[np.where(mode > 0)[0], :] = best_X
    return best_obj, mode, X_full, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Gurobi Persistent Runner with Callbacks, MIP Start & Cut-Log Parsing
# ---------------------------------------------------------------------------
def parse_gurobi_log_text(text):
    """Extract cutting plane counts and root bound fallback from Gurobi log text."""
    cuts = {}
    root_bd_log = None
    if not text:
        return cuts, root_bd_log
    lines = text.splitlines()

    in_cuts = False
    for line in lines:
        if line.strip().startswith("Cutting planes:"):
            in_cuts = True
            continue
        if in_cuts:
            if not line.strip():
                in_cuts = False
                continue
            m = re.match(r"^\s+([A-Za-z0-9 \-]+):\s+(\d+)\s*$", line)
            if m:
                cuts[m.group(1).strip()] = int(m.group(2))

    for line in lines:
        m = re.match(r"^\s*[H\*]?\s*0\s+\d+\s+\S+\s+0\s+\S+\s+\S+\s+([0-9eE\.\+\-]+)\s+", line)
        if m:
            try:
                root_bd_log = float(m.group(1))
            except ValueError:
                pass
    return cuts, root_bd_log


def solve_lp_relaxation(inst, plus=False, track_c=False):
    builder = build_cfl_track_c if track_c else build_cfl
    M = builder(inst, plus=plus, relax=True)
    opt = pyo.SolverFactory("gurobi_persistent")
    opt.set_instance(M)
    for k, v in {"OutputFlag": 0, **GUROBI_SETTINGS}.items():
        opt.set_gurobi_param(k, v)
    t0 = time.perf_counter()
    opt._solver_model.optimize()
    elapsed = time.perf_counter() - t0
    val = float(opt._solver_model.ObjVal)
    opt._solver_model.dispose()
    return val, elapsed


def solve_mip_instrumented(
    inst, plus=False, track_c=False, setting="baseline",
    time_limit=60.0, mip_start=None, record_trace=False, log_name=None,
):
    """Solve IP via Pyomo + gurobi_persistent with callbacks & in-memory log capture."""
    builder = build_cfl_track_c if track_c else build_cfl
    M = builder(inst, plus=plus, relax=False)

    opt = pyo.SolverFactory("gurobi_persistent")
    opt.set_instance(M)
    gm = opt._solver_model

    # Silence parameter-echo spam first, then apply experiment settings
    gm.setParam("OutputFlag", 0)
    params = {**GUROBI_SETTINGS, **SETTINGS[setting], "TimeLimit": float(time_limit)}
    for k, v in params.items():
        gm.setParam(k, v)

    # Enable MESSAGE callback without touching console or Gurobi's LogFile C API
    if log_name:
        gm.setParam("LogToConsole", 0)
        gm.setParam("OutputFlag", 1)

    if mip_start is not None:
        _, mode, X_full, _ = mip_start
        vmap = opt._pyomo_var_to_solver_var_map
        for i in inst["I"]:
            if not track_c:
                vmap[M.y[i]].Start = float(1 if mode[i] > 0 else 0)
            else:
                vmap[M.y1[i]].Start = float(1 if mode[i] == 1 else 0)
                vmap[M.y2[i]].Start = float(1 if mode[i] == 2 else 0)
            for j in inst["J"]:
                vmap[M.x[i, j]].Start = float(X_full[i, j])

    state = {
        "t_first_inc": None,
        "z_root": None,
        "trace": [],
        "last_node": -1,
        "log_lines": [],
    }

    def callback(model, where):
        if where == GRB.Callback.MESSAGE and log_name:
            state["log_lines"].append(model.cbGet(GRB.Callback.MSG_STRING))
        elif where == GRB.Callback.MIPSOL:
            t = model.cbGet(GRB.Callback.RUNTIME)
            nod = int(model.cbGet(GRB.Callback.MIPSOL_NODCNT))
            bst = model.cbGet(GRB.Callback.MIPSOL_OBJBST)
            bnd = model.cbGet(GRB.Callback.MIPSOL_OBJBND)
            if state["t_first_inc"] is None and bst < 1e50:
                state["t_first_inc"] = float(t)
            if record_trace:
                state["trace"].append((nod, float(bst) if bst < 1e50 else np.nan,
                                       float(bnd) if abs(bnd) < 1e50 else np.nan, float(t)))
        elif where == GRB.Callback.MIPNODE:
            nod = int(model.cbGet(GRB.Callback.MIPNODE_NODCNT))
            if nod == 0:
                bnd = model.cbGet(GRB.Callback.MIPNODE_OBJBND)
                if abs(bnd) < 1e50:
                    state["z_root"] = float(bnd) if state["z_root"] is None else max(state["z_root"], float(bnd))
        elif where == GRB.Callback.MIP:
            nod = int(model.cbGet(GRB.Callback.MIP_NODCNT))
            bst = model.cbGet(GRB.Callback.MIP_OBJBST)
            bnd = model.cbGet(GRB.Callback.MIP_OBJBND)
            t = model.cbGet(GRB.Callback.RUNTIME)
            if state["t_first_inc"] is None and bst < 1e50:
                state["t_first_inc"] = float(t)
            if nod == 0 and abs(bnd) < 1e50:
                state["z_root"] = float(bnd) if state["z_root"] is None else max(state["z_root"], float(bnd))
            if record_trace and nod > state["last_node"]:
                state["last_node"] = nod
                state["trace"].append((nod, float(bst) if bst < 1e50 else np.nan,
                                       float(bnd) if abs(bnd) < 1e50 else np.nan, float(t)))

    t0 = time.perf_counter()
    gm.optimize(callback)
    wall_time = time.perf_counter() - t0

    status = int(gm.Status)
    nodes = float(gm.NodeCount)
    sol_count = int(gm.SolCount)
    obj_val = float(gm.ObjVal) if sol_count > 0 else np.nan
    best_bd = float(gm.ObjBound) if abs(gm.ObjBound) < 1e50 else np.nan
    mip_gap = float(gm.MIPGap) if sol_count > 0 else np.nan

    feasible_ok = False
    if sol_count > 0:
        opt.load_vars()
        check_feasibility(M, inst, track_c=track_c, tol=1e-5)
        feasible_ok = True

    gm.dispose()

    log_text = "".join(state["log_lines"])
    if log_name and log_text:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / log_name).write_text(log_text, encoding="utf-8")

    cuts_dict, root_bd_log = parse_gurobi_log_text(log_text)
    z_root = state["z_root"]
    if z_root is None:
        z_root = root_bd_log if root_bd_log is not None else (best_bd if nodes <= 1 else np.nan)
    elif root_bd_log is not None:
        z_root = max(z_root, root_bd_log)

    if record_trace and sol_count > 0:
        state["trace"].append((int(nodes), obj_val, best_bd, wall_time))

    return {
        "status": status,
        "optimal": status == GRB.OPTIMAL,
        "z_ip": obj_val,
        "best_bound": best_bd,
        "mip_gap_pct": 100.0 * mip_gap if np.isfinite(mip_gap) else np.nan,
        "nodes": nodes,
        "time": wall_time,
        "t_first_inc": state["t_first_inc"] if state["t_first_inc"] is not None else (0.0 if mip_start is not None and sol_count > 0 else np.nan),
        "z_root": z_root,
        "cuts_json": json.dumps(cuts_dict, sort_keys=True),
        "feasible_ok": feasible_ok,
        "trace": state["trace"],
    }


# ---------------------------------------------------------------------------
# CSV Persistence (Resume-Safe)
# ---------------------------------------------------------------------------
def load_done_keys(csv_path, key_cols):
    done = {}
    if csv_path.is_file():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = tuple(row[c] for c in key_cols)
                done[key] = row
    return done


def append_row(csv_path, fieldnames, row):
    exists = csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# Experiment Runners
# ---------------------------------------------------------------------------
def run_main_suite(families, settings_to_run, tl_s=60.0, tl_l=30.0, resume=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lp_csv = OUT_DIR / "part3a_lp.csv"
    mip_csv = OUT_DIR / "part3_mip_runs.csv"

    lp_fields = ["family", "seed", "ratio", "model", "z_lp", "lp_time"]
    mip_fields = [
        "family", "seed", "ratio", "model", "setting",
        "z_lp", "z_root", "z_ip", "best_bound", "mip_gap_pct",
        "root_gap_pct", "gap_closed_pct", "nodes", "time", "t_first_inc",
        "heur_obj", "heur_time", "status", "optimal", "feasible_ok", "cuts_json",
    ]

    done_lp = load_done_keys(lp_csv, ("family", "seed", "ratio", "model")) if resume else {}
    done_mip = load_done_keys(mip_csv, ("family", "seed", "ratio", "model", "setting")) if resume else {}

    # Cache MIP starts per (family, seed, ratio, track_c) so CFL and CFL+ share the same start
    heur_cache = {}

    for fam in families:
        tl = tl_s if fam == "S" else tl_l
        for seed in SEEDS:
            for ratio in RATIOS:
                inst = family(fam, ratio=ratio, seed=seed)
                for model_name, plus, track_c in MODELS:
                    lp_key = (fam, str(seed), str(ratio), model_name)
                    if lp_key in done_lp:
                        z_lp = float(done_lp[lp_key]["z_lp"])
                    else:
                        z_lp, lp_time = solve_lp_relaxation(inst, plus=plus, track_c=track_c)
                        row_lp = dict(family=fam, seed=seed, ratio=ratio, model=model_name,
                                      z_lp=round(z_lp, 6), lp_time=round(lp_time, 4))
                        append_row(lp_csv, lp_fields, row_lp)
                        done_lp[lp_key] = row_lp

                    for setting in settings_to_run:
                        mip_key = (fam, str(seed), str(ratio), model_name, setting)
                        if mip_key in done_mip:
                            continue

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

                        res = solve_mip_instrumented(
                            inst, plus=plus, track_c=track_c, setting=setting,
                            time_limit=tl, mip_start=ms, record_trace=False, log_name=log_name,
                        )

                        z_ip = res["z_ip"]
                        z_root = res["z_root"]
                        root_gap = 100.0 * (z_ip - z_lp) / z_ip if np.isfinite(z_ip) and z_ip > 0 else np.nan
                        if np.isfinite(z_ip) and np.isfinite(z_root) and (z_ip - z_lp) > 1e-6:
                            gap_closed = 100.0 * (z_root - z_lp) / (z_ip - z_lp)
                        else:
                            gap_closed = np.nan

                        # Rule 2 consistency checks
                        if np.isfinite(z_ip):
                            assert z_lp <= z_ip + 1e-3, f"LP > IP on {mip_key}: {z_lp} vs {z_ip}"
                        if np.isfinite(z_root) and np.isfinite(z_ip):
                            assert z_root <= z_ip + 1e-2, f"z_root > IP on {mip_key}: {z_root} vs {z_ip}"

                        row = dict(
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
                            t_first_inc=round(res["t_first_inc"], 4) if np.isfinite(res["t_first_inc"]) else "",
                            heur_obj=round(heur_obj, 4) if np.isfinite(heur_obj) else "",
                            heur_time=round(heur_time, 4) if np.isfinite(heur_time) else "",
                            status=res["status"],
                            optimal=res["optimal"],
                            feasible_ok=res["feasible_ok"],
                            cuts_json=res["cuts_json"],
                        )
                        append_row(mip_csv, mip_fields, row)
                        done_mip[mip_key] = row
                        print(f"[{fam} s={seed} r={ratio} {model_name:6s} {setting:10s}] "
                              f"z_ip={row['z_ip']} bd={row['best_bound']} nodes={row['nodes']} t={row['time']}s",
                              flush=True)

    # Cross-setting consistency check: all optimal runs on the same (fam, seed, ratio, track_c) agree on z_ip
    verify_cross_setting_consistency(mip_csv)


def verify_cross_setting_consistency(mip_csv):
    if not mip_csv.is_file():
        return
    opt_vals = {}
    with mip_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["optimal"] == "True" and row["z_ip"] != "":
                track = "CFL-C" if "CFL-C" in row["model"] else "CFL"
                key = (row["family"], row["seed"], row["ratio"], track)
                val = float(row["z_ip"])
                if key in opt_vals:
                    assert abs(val - opt_vals[key]) <= 1e-1, (
                        f"Optimal z_IP mismatch for {key}: {val} vs {opt_vals[key]} ({row['model']}, {row['setting']})"
                    )
                else:
                    opt_vals[key] = val
    print(f"Consistency check passed: all optimal runs agree across {len(opt_vals)} instance-track pairs.")


# ---------------------------------------------------------------------------
# Part 3(d): Callback Trajectory Plot (Incumbent & Best Bound vs. Nodes)
# ---------------------------------------------------------------------------
def run_part3d_trace_plot(fam="S", seed=201, ratio=2, time_limit=60.0):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = family(fam, ratio=ratio, seed=seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=False)
    styles = {
        "baseline": ("tab:blue", "Baseline (MIPFocus=0)"),
        "mipfocus1": ("tab:orange", "Primal focus (MIPFocus=1)"),
        "mipfocus3": ("tab:green", "Bound focus (MIPFocus=3)"),
    }
    trace_rows = []
    for ax, (mname, plus, track_c) in zip(axes, [("CFL", False, False), ("CFL-C", False, True)]):
        for setting, (color, label) in styles.items():
            res = solve_mip_instrumented(
                inst, plus=plus, track_c=track_c, setting=setting,
                time_limit=time_limit, record_trace=True,
            )
            tr = res["trace"]
            if not tr:
                continue
            nods = np.array([p[0] for p in tr], dtype=float)
            inc = np.array([p[1] for p in tr], dtype=float)
            bnd = np.array([p[2] for p in tr], dtype=float)
            ax.plot(nods, inc, color=color, linestyle="-", linewidth=1.6, label=f"{label} (Incumbent)")
            ax.plot(nods, bnd, color=color, linestyle="--", linewidth=1.3, alpha=0.85, label=f"{label} (Bound)")
            for p in tr:
                trace_rows.append(dict(model=mname, setting=setting, nodes=p[0], incumbent=p[1], bound=p[2], time=p[3]))
        ax.set_title(f"{mname} ({fam}, seed={seed}, r={ratio})")
        ax.set_xlabel("Nodes explored")
        ax.set_ylabel("Objective value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_part3d_trace.pdf")
    fig.savefig(OUT_DIR / "fig_part3d_trace.png", dpi=200)
    plt.close(fig)
    with (OUT_DIR / "part3d_trace.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "setting", "nodes", "incumbent", "bound", "time"])
        w.writeheader()
        w.writerows(trace_rows)
    print(f"Saved Part 3(d) trace plot to {OUT_DIR / 'fig_part3d_trace.pdf'}")


# ---------------------------------------------------------------------------
# Part 3(f): Scaling Experiment (|I| in {20, 40, 60, 80, 100}, |J| = 5|I|)
# ---------------------------------------------------------------------------
def run_part3f_scaling(ratio=4.0, seed=201, time_limit=60.0):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sizes = [20, 40, 60, 80, 100]
    rows = []
    for m in sizes:
        n = 5 * m
        inst = generate(m=m, n=n, ratio=ratio, seed=seed)
        for mname, plus, track_c in MODELS:
            res = solve_mip_instrumented(
                inst, plus=plus, track_c=track_c, setting="baseline",
                time_limit=time_limit, record_trace=False,
            )
            row = dict(
                m=m, n=n, ratio=ratio, seed=seed, model=mname,
                nodes=max(1, int(res["nodes"])),
                time=max(1e-3, round(res["time"], 4)),
                optimal=res["optimal"],
                mip_gap_pct=round(res["mip_gap_pct"], 4) if np.isfinite(res["mip_gap_pct"]) else "",
                enum_2m=float(2 ** m),
            )
            rows.append(row)
            print(f"[Scale |I|={m:3d} |J|={n:3d} {mname:6s}] nodes={row['nodes']} t={row['time']}s opt={row['optimal']}",
                  flush=True)

    scale_csv = OUT_DIR / "part3f_scaling.csv"
    with scale_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Generate semi-log scaling plot (nodes + 2^|I| on left, time on right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    markers = {"CFL": "o-", "CFL+": "s-", "CFL-C": "^--", "CFL-C+": "d--"}
    for mname, _, _ in MODELS:
        sub = [r for r in rows if r["model"] == mname]
        ms = [r["m"] for r in sub]
        ax1.semilogy(ms, [r["nodes"] for r in sub], markers[mname], linewidth=1.6, label=mname)
        ax2.semilogy(ms, [r["time"] for r in sub], markers[mname], linewidth=1.6, label=mname)

    ax1.semilogy(sizes, [2.0 ** m for m in sizes], "k:", linewidth=1.8, label=r"$2^{|I|}$ (enumeration)")
    ax1.set_xlabel(r"Number of sites $|I|$ ($|J| = 5|I|$)")
    ax1.set_ylabel("Nodes explored (log scale)")
    ax1.set_title(f"Branch-and-Bound Nodes vs. $2^{{|I|}}$ (r={ratio:g}, seed={seed})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.axhline(time_limit, color="red", linestyle=":", linewidth=1.2, label=f"Time limit ({time_limit:g}s)")
    ax2.set_xlabel(r"Number of sites $|I|$ ($|J| = 5|I|$)")
    ax2.set_ylabel("Solve time in seconds (log scale)")
    ax2.set_title(f"Solve Time vs. $|I|$ (r={ratio:g}, seed={seed})")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_part3f_scaling.pdf")
    fig.savefig(OUT_DIR / "fig_part3f_scaling.png", dpi=200)
    plt.close(fig)
    print(f"Saved Part 3(f) scaling plot to {OUT_DIR / 'fig_part3f_scaling.pdf'}")


def main():
    parser = argparse.ArgumentParser(description="Team 2 Part 3 Gurobi experiments")
    parser.add_argument("--part", choices=["a", "b", "c", "d", "e", "f", "all"], default="all")
    parser.add_argument("--families", nargs="+", choices=["S", "L"], default=["S", "L"])
    parser.add_argument("--tl-s", type=float, default=60.0, help="Time limit (s) for Family S")
    parser.add_argument("--tl-l", type=float, default=30.0, help="Time limit (s) for Family L")
    parser.add_argument("--tl-f", type=float, default=60.0, help="Time limit (s) for Part 3(f)")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite instead of resuming CSVs")
    args = parser.parse_args()

    # Make sure local gurobi.lic is picked up if present
    lic = BASE_DIR / "gurobi.lic"
    if lic.is_file():
        os.environ.setdefault("GRB_LICENSE_FILE", str(lic))

    part_settings = {
        "a": ["baseline"],
        "b": ["baseline", "heuristics"],
        "c": ["baseline", "varbranch2", "varbranch3", "mipstart"],
        "d": ["baseline", "mipfocus1", "mipfocus3"],
        "e": ["baseline", "cuts2", "implied2"],
        "all": list(SETTINGS.keys()),
    }

    t0 = time.perf_counter()
    if args.part in part_settings:
        run_main_suite(
            families=args.families,
            settings_to_run=part_settings[args.part],
            tl_s=args.tl_s,
            tl_l=args.tl_l,
            resume=not args.no_resume,
        )
    if args.part in ("d", "all"):
        # Representative trace plot (change fam="L", ratio=4 if you prefer a Family L tree)
        run_part3d_trace_plot(fam="S", seed=201, ratio=2, time_limit=args.tl_s)
    if args.part in ("f", "all"):
        run_part3f_scaling(ratio=4.0, seed=201, time_limit=args.tl_f)

    print(f"\nDone in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()