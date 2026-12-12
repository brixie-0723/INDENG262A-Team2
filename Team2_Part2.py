# -*- coding: utf-8 -*-
import time
import numpy as np
import pyomo.environ as pyo
from cfl_data import family
from cfl_model import solve
from Team2_Part1 import build_cfl, build_cfl_track_c


def eval_cfl_lagrangian(lam, f, q, d, C, use_d_bound=True, use_knapsack=False):
    """Evaluate w(lam) and supergradient g for (CFL)."""
    m, n = C.shape
    P = lam[None, :] - C  # net profit per unit shipped

    if use_d_bound:
        order = np.argsort(-P, axis=1)
        P_sorted = np.take_along_axis(P, order, axis=1)
        d_sorted = d[order]
        d_pos = np.where(P_sorted > 0, d_sorted, 0.0)
        cum_d = np.cumsum(d_pos, axis=1)
        ship_sorted = np.clip(q[:, None] - (cum_d - d_pos), 0.0, d_pos)
        a = f - np.sum(P_sorted * ship_sorted, axis=1)
        X_open = np.zeros((m, n))
        np.put_along_axis(X_open, order, ship_sorted, axis=1)
    else:
        best_j = np.argmax(P, axis=1)
        best_p = P[np.arange(m), best_j]
        a = f - q * np.maximum(0.0, best_p)
        X_open = np.zeros((m, n))
        pos = best_p > 0
        X_open[pos, best_j[pos]] = q[pos]

    if not use_knapsack:
        y = (a < 0).astype(float)
        val = float(np.dot(lam, d) + np.sum(np.minimum(0.0, a)))
    else:
        D = int(round(np.sum(d)))
        q_int = np.round(q).astype(int)
        y = np.zeros(m, dtype=float)
        neg_idx = np.where(a <= 0)[0]
        pos_idx = np.where(a > 0)[0]
        y[neg_idx] = 1.0
        D_rem = D - int(np.sum(q_int[neg_idx]))
        if D_rem > 0:
            INF = 1e30
            dp = np.full(D_rem + 1, INF)
            dp[0] = 0.0
            k_pos = len(pos_idx)
            take = np.zeros((k_pos, D_rem + 1), dtype=bool)
            prev_w = np.full((k_pos, D_rem + 1), -1, dtype=int)
            for idx_k, i in enumerate(pos_idx):
                qi, ai = int(q_int[i]), a[i]
                old_dp = dp.copy()
                if qi < D_rem:
                    cand = old_dp[:D_rem - qi] + ai
                    better = cand < dp[qi:D_rem]
                    dp[qi:D_rem] = np.where(better, cand, dp[qi:D_rem])
                    take[idx_k, qi:D_rem] = better
                    prev_w[idx_k, qi:D_rem] = np.where(better, np.arange(D_rem - qi), -1)
                start_u = max(0, D_rem - qi)
                best_u = start_u + int(np.argmin(old_dp[start_u:D_rem + 1]))
                if old_dp[best_u] + ai < dp[D_rem]:
                    dp[D_rem] = old_dp[best_u] + ai
                    take[idx_k, D_rem] = True
                    prev_w[idx_k, D_rem] = best_u
            w_cur = D_rem
            for idx_k in range(k_pos - 1, -1, -1):
                if take[idx_k, w_cur]:
                    y[pos_idx[idx_k]] = 1.0
                    w_cur = prev_w[idx_k, w_cur]
        val = float(np.dot(lam, d) + np.dot(a, y))

    X = X_open * y[:, None]
    g = d - np.sum(X, axis=0)
    return val, g


def eval_track_c_lagrangian(lam, f, q, f2, q2, d, C, use_d_bound=True, use_knapsack=False):
    """Evaluate w_C(lam) and supergradient g for Track C (Modular Capacity)."""
    m, n = C.shape
    P = lam[None, :] - C

    if use_d_bound:
        order = np.argsort(-P, axis=1)
        P_sorted = np.take_along_axis(P, order, axis=1)
        d_sorted = d[order]
        d_pos = np.where(P_sorted > 0, d_sorted, 0.0)
        cum_d = np.cumsum(d_pos, axis=1)
        prev_cum = cum_d - d_pos

        ship1 = np.clip(q[:, None] - prev_cum, 0.0, d_pos)
        a1 = f - np.sum(P_sorted * ship1, axis=1)
        X1 = np.zeros((m, n))
        np.put_along_axis(X1, order, ship1, axis=1)

        ship2 = np.clip(q2[:, None] - prev_cum, 0.0, d_pos)
        a2 = f2 - np.sum(P_sorted * ship2, axis=1)
        X2 = np.zeros((m, n))
        np.put_along_axis(X2, order, ship2, axis=1)
    else:
        best_j = np.argmax(P, axis=1)
        best_p = P[np.arange(m), best_j]
        pos_p = np.maximum(0.0, best_p)
        a1 = f - q * pos_p
        a2 = f2 - q2 * pos_p
        X1, X2 = np.zeros((m, n)), np.zeros((m, n))
        pos = best_p > 0
        X1[pos, best_j[pos]] = q[pos]
        X2[pos, best_j[pos]] = q2[pos]

    costs = np.stack([np.zeros(m), a1, a2], axis=1)
    choice = np.argmin(costs, axis=1)

    if not use_knapsack:
        val = float(np.dot(lam, d) + np.sum(costs[np.arange(m), choice]))
    else:
        D = int(round(np.sum(d)))
        caps = np.stack([np.zeros(m, dtype=int), np.round(q).astype(int), np.round(q2).astype(int)], axis=1)
        base_cap = int(np.sum(caps[np.arange(m), choice]))
        base_cost = float(np.sum(costs[np.arange(m), choice]))
        D_rem = D - base_cap
        if D_rem <= 0:
            val = float(np.dot(lam, d) + base_cost)
        else:
            upgrades = []
            for i in range(m):
                c0 = choice[i]
                q0, v0 = int(caps[i, c0]), costs[i, c0]
                opts = [(opt_id, int(caps[i, opt_id] - q0), float(costs[i, opt_id] - v0))
                        for opt_id in (1, 2) if caps[i, opt_id] > q0]
                if opts:
                    upgrades.append((i, opts))
            INF = 1e30
            dp = np.full(D_rem + 1, INF)
            dp[0] = 0.0
            num_u = len(upgrades)
            chosen_opt = np.zeros((num_u, D_rem + 1), dtype=np.int8)
            prev_w = np.full((num_u, D_rem + 1), -1, dtype=int)
            for idx_u, (i, opts) in enumerate(upgrades):
                old_dp = dp.copy()
                for opt_id, dq, dv in opts:
                    if dq < D_rem:
                        cand = old_dp[:D_rem - dq] + dv
                        better = cand < dp[dq:D_rem]
                        dp[dq:D_rem] = np.where(better, cand, dp[dq:D_rem])
                        chosen_opt[idx_u, dq:D_rem] = np.where(better, opt_id, chosen_opt[idx_u, dq:D_rem])
                        prev_w[idx_u, dq:D_rem] = np.where(better, np.arange(D_rem - dq), prev_w[idx_u, dq:D_rem])
                    start_u = max(0, D_rem - dq)
                    best_u = start_u + int(np.argmin(old_dp[start_u:D_rem + 1]))
                    if old_dp[best_u] + dv < dp[D_rem]:
                        dp[D_rem] = old_dp[best_u] + dv
                        chosen_opt[idx_u, D_rem] = opt_id
                        prev_w[idx_u, D_rem] = best_u
            w_cur = D_rem
            for idx_u in range(num_u - 1, -1, -1):
                opt_id = chosen_opt[idx_u, w_cur]
                if opt_id > 0:
                    choice[upgrades[idx_u][0]] = opt_id
                    w_cur = prev_w[idx_u, w_cur]
            val = float(np.dot(lam, d) + base_cost + dp[D_rem])

    y1 = (choice == 1).astype(float)
    y2 = (choice == 2).astype(float)
    X = X1 * y1[:, None] + X2 * y2[:, None]
    g = d - np.sum(X, axis=0)
    return val, g


def subgradient_method(inst, track_c=False, use_d_bound=True, use_knapsack=False,
                       lam0=None, ub=None, max_iter=1500, pi0=2.0, stall_limit=30):
    I, J = inst['I'], inst['J']
    f = np.array(inst['f'], float)
    q = np.array(inst['q'], float)
    d = np.array(inst['d'], float)
    C = np.array([[inst['c'][i, j] for j in J] for i in I], dtype=float)
    f2 = np.array(inst['f2'], float) if track_c else None
    q2 = np.array(inst['q2'], float) if track_c else None

    if lam0 is None:
        if not track_c:
            lam = np.min(C + (f / q)[:, None], axis=0)
        else:
            lam = np.min(np.minimum(C + (f / q)[:, None], C + (f2 / q2)[:, None]), axis=0)
    else:
        lam = np.array(lam0, dtype=float).copy()

    if ub is None:
        order_i = np.argsort((f2 / q2) if track_c else (f / q))
        rem_d = d.copy()
        ub = 0.0
        for i in order_i:
            if np.sum(rem_d) <= 1e-9:
                break
            ub += (f2[i] if track_c else f[i])
            rem_q = (q2[i] if track_c else q[i])
            for j in np.argsort(C[i]):
                if rem_d[j] > 0 and rem_q > 0:
                    s = min(rem_d[j], rem_q)
                    ub += s * C[i, j]
                    rem_d[j] -= s
                    rem_q -= s

    best_w, best_lam = -1e30, lam.copy()
    pi = pi0 if use_d_bound else 0.5
    stall = 0
    w0, g0_norm = None, None

    for k in range(max_iter):
        if not track_c:
            w, g = eval_cfl_lagrangian(lam, f, q, d, C, use_d_bound, use_knapsack)
        else:
            w, g = eval_track_c_lagrangian(lam, f, q, f2, q2, d, C, use_d_bound, use_knapsack)

        if k == 0:
            w0, g0_norm = w, float(np.linalg.norm(g))
        if w > best_w + 1e-6:
            best_w, best_lam, stall = w, lam.copy(), 0
        else:
            stall += 1
            if stall >= stall_limit:
                pi *= 0.5
                stall = 0
                if pi < 1e-6:
                    break

        g_norm2 = float(np.dot(g, g))
        if g_norm2 < 1e-12:
            break

        if use_d_bound:
            target = max(ub, best_w * 1.005 + 1.0)
        else:
            target = best_w + max(50.0, 0.01 * abs(best_w))
        lam = lam + (pi * (target - w) / g_norm2) * g

    return best_w, w0, g0_norm, best_lam


def run_family(fam, seeds=(201, 202, 203), ratios=(2, 4, 8), time_limit=60):
    print(f"\n==================== FAMILY {fam} ====================")
    max_it = 1800 if fam == 'S' else 1000
    kn_it = 1200 if fam == 'S' else 400

    for track_c in (False, True):
        label = "Track C (Modular)" if track_c else "Base (CFL)"
        print(f"\n--- {label} ---")
        print(f"{'s':>3} {'r':>1} | {'LP':>10} {'w_no_d':>10} | {'LP+':>10} {'w_d':>10} {'w(lam*)':>10} {'||g0||':>7} | {'w_knap':>10} {'IP':>10}")
        print("-" * 102)
        for seed in seeds:
            for ratio in ratios:
                inst = family(fam, ratio=ratio, seed=seed)
                builder = build_cfl_track_c if track_c else build_cfl

                lp = builder(inst, plus=False, relax=True)
                z_lp, _, _ = solve(lp)

                lp_p = builder(inst, plus=True, relax=True)
                z_lpp, _, _ = solve(lp_p)
                duals_p = np.array([lp_p.dual[lp_p.demand[j]] for j in inst['J']], dtype=float)

                # Use LP+ formulation for faster IP solve; add TimeLimit for Family L if needed
                ip = builder(inst, plus=True, relax=False)
                z_ip, _, _ = solve(ip, TimeLimit=time_limit)

                w_nod, _, _, _ = subgradient_method(inst, track_c=track_c, use_d_bound=False, max_iter=max_it)
                w_d, _, _, best_lam = subgradient_method(inst, track_c=track_c, use_d_bound=True, max_iter=max_it)
                w_from_dual, w0_dual, g0_norm, _ = subgradient_method(
                    inst, track_c=track_c, use_d_bound=True, lam0=duals_p, max_iter=150
                )
                # Warm-start knapsack subgradient from best_lam of w_d
                w_kn, _, _, _ = subgradient_method(
                    inst, track_c=track_c, use_d_bound=True, use_knapsack=True,
                    lam0=best_lam, max_iter=kn_it, pi0=0.5, stall_limit=25
                )

                # Consistency checks (Rule 2)
                assert w_nod <= z_lp + 1e-3, f"w_no_d > z_LP: {w_nod} vs {z_lp}"
                assert w_d <= z_ip + 1e-3, f"w_d > z_IP: {w_d} vs {z_ip}"
                assert w_kn <= z_ip + 1e-3, f"w_knap > z_IP: {w_kn} vs {z_ip}"
                assert w_kn >= w_d - 1e-2, f"w_knap < w_d: {w_kn} vs {w_d}"
                if not track_c:
                    assert abs(w0_dual - z_lpp) <= 1e-2, f"w(lam*) != LP+: {w0_dual} vs {z_lpp}"

                print(f"{seed:>3} {ratio:>1} | {z_lp:>10.2f} {w_nod:>10.2f} | {z_lpp:>10.2f} {w_d:>10.2f} "
                      f"{w0_dual:>10.2f} {g0_norm:>7.1f} | {w_kn:>10.2f} {z_ip:>10.2f}")


if __name__ == '__main__':
    t0 = time.time()
    run_family('S', time_limit=60)
    run_family('L', time_limit=120)
    print(f"\nAll Part 2 runs and consistency checks completed in {time.time() - t0:.1f}s.")