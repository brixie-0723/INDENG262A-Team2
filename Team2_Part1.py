# -*- coding: utf-8 -*-
import pyomo.environ as pyo
from cfl_data import family
from cfl_model import solve


def build_cfl(inst, plus=False, relax=False):
    # Base (CFL) or strengthened (CFL+) formulation.
    M = pyo.ConcreteModel()
    M.I = pyo.Set(initialize=inst['I'])
    M.J = pyo.Set(initialize=inst['J'])
    M.y = pyo.Var(M.I, bounds=(0, 1), within=pyo.Reals if relax else pyo.Binary)
    M.x = pyo.Var(M.I, M.J, within=pyo.NonNegativeReals)

    M.obj = pyo.Objective(
        expr=sum(inst['f'][i] * M.y[i] for i in M.I)
        + sum(inst['c'][i, j] * M.x[i, j] for i in M.I for j in M.J)
    )
    M.demand = pyo.Constraint(
        M.J, rule=lambda M, j: sum(M.x[i, j] for i in M.I) == inst['d'][j]
    )
    M.capacity = pyo.Constraint(
        M.I, rule=lambda M, i: sum(M.x[i, j] for j in M.J) <= inst['q'][i] * M.y[i]
    )
    if plus:
        M.vub = pyo.Constraint(
            M.I, M.J, rule=lambda M, i, j: M.x[i, j] <= inst['d'][j] * M.y[i]
        )
    if relax:
        M.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return M


def build_cfl_track_c(inst, plus=False, relax=False):
    # Track C (Modular Capacity): (CFL-C) or strengthened (CFL-C+).
    M = pyo.ConcreteModel()
    M.I = pyo.Set(initialize=inst['I'])
    M.J = pyo.Set(initialize=inst['J'])
    dom = pyo.Reals if relax else pyo.Binary
    M.y1 = pyo.Var(M.I, bounds=(0, 1), within=dom)
    M.y2 = pyo.Var(M.I, bounds=(0, 1), within=dom)
    M.x = pyo.Var(M.I, M.J, within=pyo.NonNegativeReals)

    M.obj = pyo.Objective(
        expr=sum(inst['f'][i] * M.y1[i] + inst['f2'][i] * M.y2[i] for i in M.I)
        + sum(inst['c'][i, j] * M.x[i, j] for i in M.I for j in M.J)
    )
    M.demand = pyo.Constraint(
        M.J, rule=lambda M, j: sum(M.x[i, j] for i in M.I) == inst['d'][j]
    )
    M.capacity = pyo.Constraint(
        M.I,
        rule=lambda M, i: sum(M.x[i, j] for j in M.J)
        <= inst['q'][i] * M.y1[i] + inst['q2'][i] * M.y2[i],
    )
    M.module_excl = pyo.Constraint(
        M.I, rule=lambda M, i: M.y1[i] + M.y2[i] <= 1
    )
    if plus:
        M.vub = pyo.Constraint(
            M.I,
            M.J,
            rule=lambda M, i, j: M.x[i, j] <= inst['d'][j] * (M.y1[i] + M.y2[i]),
        )
    if relax:
        M.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return M


def check_feasibility(M, inst, track_c=False, tol=1e-6):
    # Verify demand, capacity, and integrality of an IP solution.
    for j in inst['J']:
        assert abs(sum(pyo.value(M.x[i, j]) for i in inst['I']) - inst['d'][j]) <= tol
    for i in inst['I']:
        shipped = sum(pyo.value(M.x[i, j]) for j in inst['J'])
        if not track_c:
            yi = pyo.value(M.y[i])
            assert min(abs(yi), abs(yi - 1)) <= tol
            assert shipped <= inst['q'][i] * yi + tol
        else:
            y1, y2 = pyo.value(M.y1[i]), pyo.value(M.y2[i])
            assert min(abs(y1), abs(y1 - 1)) <= tol and min(abs(y2), abs(y2 - 1)) <= tol
            assert y1 + y2 <= 1 + tol
            assert shipped <= inst['q'][i] * y1 + inst['q2'][i] * y2 + tol


if __name__ == '__main__':
    print(f"{'Seed':>4} {'r':>2} | {'CFL LP':>9} {'CFL+ LP':>9} {'CFL IP':>9} {'N_CFL':>6} {'N_CFL+':>6} | "
          f"{'CFL-C LP':>9} {'CFL-C+ LP':>9} {'CFL-C IP':>9} {'N_CFL-C':>6} {'N_CFL-C+':>6}")
    print("-" * 112)

    for seed in (201, 202, 203):
        for ratio in (2, 4, 8):
            inst = family('S', ratio=ratio, seed=seed)
            tag = f"S_r{ratio}_s{seed}"
            save_lp = (seed == 201 and ratio == 2)

            lp = build_cfl(inst, plus=False, relax=True)
            z_lp, _, _ = solve(lp, lp_file=f"cfl_{tag}_lp.lp" if save_lp else None)

            lp_p = build_cfl(inst, plus=True, relax=True)
            z_lp_p, _, _ = solve(lp_p, lp_file=f"cflp_{tag}_lp.lp" if save_lp else None)

            ip = build_cfl(inst, plus=False, relax=False)
            z_ip, n_ip, _ = solve(ip, lp_file=f"cfl_{tag}_ip.lp" if save_lp else None)
            check_feasibility(ip, inst, track_c=False)

            ip_p = build_cfl(inst, plus=True, relax=False)
            z_ip_p, n_ip_p, _ = solve(ip_p)
            check_feasibility(ip_p, inst, track_c=False)

            lp_c = build_cfl_track_c(inst, plus=False, relax=True)
            z_lpc, _, _ = solve(lp_c, lp_file=f"cflc_{tag}_lp.lp" if save_lp else None)

            lp_cp = build_cfl_track_c(inst, plus=True, relax=True)
            z_lpcp, _, _ = solve(lp_cp, lp_file=f"cflcp_{tag}_lp.lp" if save_lp else None)

            ip_c = build_cfl_track_c(inst, plus=False, relax=False)
            z_ipc, n_ipc, _ = solve(ip_c, lp_file=f"cflc_{tag}_ip.lp" if save_lp else None)
            check_feasibility(ip_c, inst, track_c=True)

            ip_cp = build_cfl_track_c(inst, plus=True, relax=False)
            z_ipcp, n_ipcp, _ = solve(ip_cp)
            check_feasibility(ip_cp, inst, track_c=True)

            # Consistency checks
            assert z_lp <= z_lp_p + 1e-5 and z_lp_p <= z_ip + 1e-5
            assert abs(z_ip - z_ip_p) <= 1e-4
            assert z_lpc <= z_lpcp + 1e-5 and z_lpcp <= z_ipc + 1e-5
            assert abs(z_ipc - z_ipcp) <= 1e-4
            assert z_ipc <= z_ip + 1e-4

            print(f"{seed:>4} {ratio:>2} | {z_lp:>9.2f} {z_lp_p:>9.2f} {z_ip:>9.2f} {n_ip:>6.0f} {n_ip_p:>6.0f} | "
                  f"{z_lpc:>9.2f} {z_lpcp:>9.2f} {z_ipc:>9.2f} {n_ipc:>6.0f} {n_ipcp:>6.0f}")

            if save_lp:
                print("\n--- Representative Instance Details (S, ratio=2, seed=201) ---")
                print("CFL  LP first 5 demand duals:", [round(lp.dual[lp.demand[j]], 2) for j in inst['J'][:5]])
                print("CFL+ LP first 5 demand duals:", [round(lp_p.dual[lp_p.demand[j]], 2) for j in inst['J'][:5]])
                print("CFL  IP open sites:", [i for i in inst['I'] if pyo.value(ip.y[i]) > 0.5])
                print("CFL-C  IP open small:", [i for i in inst['I'] if pyo.value(ip_c.y1[i]) > 0.5],
                      "open large:", [i for i in inst['I'] if pyo.value(ip_c.y2[i]) > 0.5])
                print()