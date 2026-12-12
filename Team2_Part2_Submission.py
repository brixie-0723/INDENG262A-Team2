import argparse
import csv
from itertools import product
import os
from pathlib import Path
import time

import numpy as np
from cfl_data import family


def instance_arrays(inst):
    sites, customers = inst["I"], inst["J"]
    f = np.asarray([inst["f"][i] for i in sites], dtype=float)
    q = np.asarray([inst["q"][i] for i in sites], dtype=float)
    d = np.asarray([inst["d"][j] for j in customers], dtype=float)
    C = np.asarray([[inst["c"][i, j] for j in customers] for i in sites], dtype=float)
    f2 = np.asarray([inst["f2"][i] for i in sites], dtype=float) if "f2" in inst else None
    q2 = np.asarray([inst["q2"][i] for i in sites], dtype=float) if "q2" in inst else None
    return f, q, d, C, f2, q2


def _capped_shipments(gains, demand, capacities):
    order = np.argsort(-gains, axis=1)
    ranked_gains = np.take_along_axis(gains, order, axis=1)
    available = np.where(ranked_gains > 0, demand[order], 0.0)
    used_before = np.cumsum(available, axis=1) - available
    for capacity in capacities:
        ranked_x = np.clip(capacity[:, None] - used_before, 0.0, available)
        x = np.zeros(gains.shape)
        np.put_along_axis(x, order, ranked_x, axis=1)
        yield ranked_gains, ranked_x, x


def _site_options(lam, f, q, d, C, f2=None, q2=None, *, capped=True, customer_order=False):
    gains = lam[None, :] - C
    fees = [f] if f2 is None else [f, f2]
    capacities = [q] if f2 is None else [q, q2]
    costs, shipments = [], []
    if capped:
        profiles = _capped_shipments(gains, d, capacities)
        for fee, (ranked_gains, ranked_x, x) in zip(fees, profiles):
            if customer_order:
                shipping_cost = np.array([(-g) @ row for g, row in zip(gains, x)])
                costs.append(fee + shipping_cost)
            else:
                costs.append(fee - np.sum(ranked_gains * ranked_x, axis=1))
            shipments.append(x)
    else:
        # Without shipment caps, all capacity goes to the customer with the highest positive gain.
        sites = np.arange(len(f))
        customer = np.argmax(gains, axis=1)
        best_gain = gains[sites, customer]
        profitable = best_gain > 0
        for fee, capacity in zip(fees, capacities):
            x = np.zeros(gains.shape)
            x[sites[profitable], customer[profitable]] = capacity[profitable]
            costs.append(fee - capacity * np.maximum(0.0, best_gain))
            shipments.append(x)
    return np.column_stack(costs), np.column_stack(capacities), np.stack(shipments, axis=1)


def _choose_sites(costs):
    with_closed = np.column_stack((np.zeros(len(costs)), costs))
    return np.argmin(with_closed, axis=1)


def _cover_base_table(a, q, demand):
    """Open sites with nonpositive net cost, then cover the remaining demand."""
    D = int(round(demand))
    q_int = np.round(q).astype(int)
    y = np.zeros(len(a), dtype=float)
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
    return np.dot(a, y), y.astype(int)


def _cover_modules_table(costs, q, q2, choice, demand, price_constant):
    """Choose module upgrades to cover the remaining demand."""
    m = len(choice)
    D = int(round(demand))
    caps = np.stack([np.zeros(m, dtype=int), np.round(q).astype(int), np.round(q2).astype(int)], axis=1)
    base_cap = int(np.sum(caps[np.arange(m), choice]))
    base_cost = float(np.sum(costs[np.arange(m), choice]))
    D_rem = D - base_cap
    if D_rem <= 0:
        return float(price_constant + base_cost), choice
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
    return float(price_constant + base_cost + dp[D_rem]), choice


def _evaluate_cd(lam, f, q, d, C, f2=None, q2=None, *, use_d_bound=True, use_knapsack=False):
    costs, capacities, shipments = _site_options(
        lam, f, q, d, C, f2, q2, capped=use_d_bound
    )
    choice = _choose_sites(costs)
    sites = np.arange(len(f))
    price_constant = np.dot(lam, d)
    if not use_knapsack:
        selected_cost = np.column_stack((np.zeros(len(f)), costs))[sites, choice]
        value = float(price_constant + np.sum(selected_cost))
    elif f2 is None:
        cost, choice = _cover_base_table(costs[:, 0], capacities[:, 0], np.sum(d))
        value = float(price_constant + cost)
    else:
        with_closed = np.column_stack((np.zeros(len(f)), costs))
        value, choice = _cover_modules_table(with_closed, q, q2, choice, np.sum(d), price_constant)
    x = shipments[:, 0, :] * (choice == 1)[:, None]
    if f2 is not None:
        x += shipments[:, 1, :] * (choice == 2)[:, None]
    return value, d - np.sum(x, axis=0)


def eval_cfl_lagrangian(lam, f, q, d, C, use_d_bound=True, use_knapsack=False):
    return _evaluate_cd(lam, f, q, d, C, use_d_bound=use_d_bound, use_knapsack=use_knapsack)


def eval_track_c_lagrangian(lam, f, q, f2, q2, d, C, use_d_bound=True, use_knapsack=False):
    return _evaluate_cd(lam, f, q, d, C, f2, q2, use_d_bound=use_d_bound, use_knapsack=use_knapsack)


def subgradient_method(inst, track_c=False, use_d_bound=True, use_knapsack=False,
                       lam0=None, ub=None, max_iter=1500, pi0=2.0, stall_limit=30):
    f, q, d, C, f2, q2 = instance_arrays(inst)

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


def cold_budget(family_name):
    return 1800 if family_name == "S" else 1000


def lp_benchmarks(inst, builder):
    from cfl_model import solve
    ordinary_lp = solve(builder(inst, plus=False, relax=True))[0]
    strengthened = builder(inst, plus=True, relax=True)
    lp_plus = solve(strengthened)[0]
    prices = np.array([strengthened.dual[strengthened.demand[j]] for j in inst["J"]])
    return ordinary_lp, lp_plus, prices


def run_family(fam, seeds=(201, 202, 203), ratios=(2, 4, 8), time_limit=60):
    """Part (c). Compare the subgradient bounds with LP, LP+ and IP."""
    from cfl_model import solve
    from Team2_Part1 import build_cfl, build_cfl_track_c

    print(f"\n==================== FAMILY {fam} ====================")
    max_it = cold_budget(fam)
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

                z_lp, z_lpp, duals_p = lp_benchmarks(inst, builder)
                # IP is the incumbent at the time limit.
                ip = builder(inst, plus=True, relax=False)
                z_ip, _, _ = solve(ip, TimeLimit=time_limit)

                w_nod, _, _, _ = subgradient_method(inst, track_c=track_c, use_d_bound=False, max_iter=max_it)
                w_d, _, _, best_lam = subgradient_method(inst, track_c=track_c, use_d_bound=True, max_iter=max_it)
                _, w0_dual, g0_norm, _ = subgradient_method(
                    inst, track_c=track_c, use_d_bound=True, lam0=duals_p, max_iter=150
                )
                # (c) Continue updating the multipliers with the capacity cover imposed.
                w_kn, _, _, _ = subgradient_method(
                    inst, track_c=track_c, use_d_bound=True, use_knapsack=True,
                    lam0=best_lam, max_iter=kn_it, pi0=0.5, stall_limit=25
                )

                assert w_nod <= z_lp + 1e-3, f"w_no_d > z_LP: {w_nod} vs {z_lp}"
                assert w_d <= z_ip + 1e-3, f"w_d > z_IP: {w_d} vs {z_ip}"
                assert w_kn <= z_ip + 1e-3, f"w_knap > z_IP: {w_kn} vs {z_ip}"
                assert w_kn >= w_d - 1e-2, f"w_knap < w_d: {w_kn} vs {w_d}"
                if not track_c:
                    assert abs(w0_dual - z_lpp) <= 1e-2, f"w(lam*) != LP+: {w0_dual} vs {z_lpp}"

                print(f"{seed:>3} {ratio:>1} | {z_lp:>10.2f} {w_nod:>10.2f} | {z_lpp:>10.2f} {w_d:>10.2f} "
                      f"{w0_dual:>10.2f} {g0_norm:>7.1f} | {w_kn:>10.2f} {z_ip:>10.2f}")


def capped_dual_optimum(inst):
    """Use a separate shipment bound for each module and allow one module per site."""
    import pyomo.environ as pyo
    from cfl_model import solve
    from Team2_Part1 import build_cfl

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
    """Part (d). Compare capped and uncapped Track C bounds with both starts."""
    return track_c_start_comparison(fam, seed, ratio, subgradient_method)


def track_c_start_comparison(fam, seed, ratio, subgradient):
    from Team2_Part1 import build_cfl_track_c

    inst = family(fam, ratio=ratio, seed=seed)
    ordinary_lp, lp_plus, prices = lp_benchmarks(inst, build_cfl_track_c)
    row = dict(family=fam, seed=seed, ratio=ratio, model="Track C",
               lp=ordinary_lp, lp_plus=lp_plus, uncapped_dual_optimum=ordinary_lp,
               capped_dual_optimum=capped_dual_optimum(inst))

    for label, capped in (("capped", True), ("uncapped", False)):
        best, _, _, _ = subgradient(
            inst, track_c=True, use_d_bound=capped, max_iter=cold_budget(fam)
        )
        # Start both variants at the LP+ demand multipliers.
        warm_best, first, norm, _ = subgradient(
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


# (e) Feasible IP costs used as upper bounds in the Polyak step.
REPORTED_PRIMAL_UB = {
    ('S', 201, 2, 'CFL'): 57298.29,
    ('S', 201, 2, 'CFL-C'): 52712.35,
    ('L', 203, 8, 'CFL'): 197154.70,
    ('L', 203, 8, 'CFL-C'): 196238.89,
}


def site_options(lam, f, q, d, C, f2=None, q2=None):
    return _site_options(lam, f, q, d, C, f2, q2, customer_order=True)


def evaluate_original(lam, f, q, d, C, f2=None, q2=None):
    """Evaluate the bound without the capacity cover."""
    a, _, shipments = site_options(lam, f, q, d, C, f2, q2)
    m, K = a.shape
    y = np.zeros((m, K), dtype=np.int8)
    x = np.zeros((m, len(d)), dtype=float)
    value = float(lam @ d)
    for i, choice in enumerate(_choose_sites(a)):
        best_k = choice - 1
        if best_k >= 0:
            y[i, best_k] = 1
            x[i] = shipments[i, best_k]
            value += a[i, best_k]
    return value, d - x.sum(axis=0), y, x


def exact_cover_dp(costs, capacities, total_demand):
    """Covering knapsack DP with remaining demand as the state."""
    costs = np.asarray(costs, dtype=float)
    capacities = np.asarray(capacities, dtype=float)
    if costs.shape != capacities.shape or costs.ndim != 2:
        raise ValueError('Cost/capacity arrays must have the same (sites, modules) shape')
    if not np.allclose(capacities, np.rint(capacities), rtol=0, atol=1e-9):
        raise ValueError('Exact integer-capacity DP requires integer capacities')
    if not np.isclose(total_demand, round(total_demand), rtol=0, atol=1e-9):
        raise ValueError('Exact integer-capacity DP requires integer demand')
    cap = np.rint(capacities).astype(int)
    D = int(round(total_demand))
    m, K = costs.shape
    states = np.arange(D + 1)
    dp = np.full(D + 1, np.inf)
    dp[0] = 0.0
    take = np.zeros((m, D + 1), dtype=np.int8)

    for i in range(m):
        new = dp.copy()
        for k in range(K):
            candidate = dp[np.maximum(0, states - cap[i, k])] + costs[i, k]
            better = candidate < new - 1e-10
            new = np.where(better, candidate, new)
            take[i, better] = k + 1
        dp = new

    if not np.isfinite(dp[D]):
        raise RuntimeError('Covering knapsack is infeasible')
    y = np.zeros((m, K), dtype=np.int8)
    r = D
    for i in range(m - 1, -1, -1):
        k = int(take[i, r]) - 1
        if k >= 0:
            y[i, k] = 1
            r = max(0, r - cap[i, k])
    if r or np.any(y.sum(axis=1) > 1) or (y * cap).sum() < D:
        raise AssertionError('Invalid DP reconstruction')
    dp_cost = float(dp[D])
    if not np.isclose(dp_cost, float((y * costs).sum()), atol=1e-5):
        raise AssertionError('DP objective and reconstructed decisions disagree')
    return dp_cost, y


def evaluate_with_cover(lam, f, q, d, C, f2=None, q2=None):
    a, capacities, shipments = site_options(lam, f, q, d, C, f2, q2)
    cover_cost, y = exact_cover_dp(a, capacities, d.sum())
    x = (shipments * y[:, :, None]).sum(axis=1)
    value = float(lam @ d + cover_cost)
    return value, d - x.sum(axis=0), y, x


def primal_upper_bound(f, q, d, C, f2=None, q2=None):
    """Construct a feasible upper bound by opening sites and assigning demand."""
    m = len(f)
    track_c = f2 is not None
    candidates = []
    for ranking in ('f/q', 'f/qplus', 'nearest'):
        if not track_c:
            if ranking == 'f/q':
                score = f / q
            elif ranking == 'f/qplus':
                score = f / q + C.min(axis=1)
            else:
                score = f / q + C.min(axis=1)
            order = np.argsort(score)
            opts = [(int(i), float(q[i]), float(f[i])) for i in order]
        else:
            base = np.minimum(f / q, f2 / q2)
            score = base if ranking == 'f/q' else base + (C.mean(axis=1) if ranking == 'nearest' else C.min(axis=1))
            order = np.argsort(score)
            opts = []
            for i in order:
                use_large = f2[i] / q2[i] < f[i] / q[i]
                opts.append((int(i), float(q2[i] if use_large else q[i]), float(f2[i] if use_large else f[i])))
        chosen, total_capacity = [], 0.0
        for option in opts:
            chosen.append(option)
            total_capacity += option[1]
            if total_capacity >= d.sum():
                break
        if total_capacity < d.sum():
            raise RuntimeError('No feasible primal configuration found')
        candidates.append(chosen)
    candidates.append([(i, float(q2[i] if track_c else q[i]), float(f2[i] if track_c else f[i])) for i in range(m)])

    best = np.inf
    for options in candidates:
        indices = np.array([i for i, _, _ in options], dtype=int)
        rem_capacity = np.array([cap for _, cap, _ in options], dtype=float)
        objective = sum(fixed for _, _, fixed in options)
        for j in np.argsort(-d):
            remaining = float(d[j])
            for p in np.argsort(C[indices, j]):
                amount = min(remaining, rem_capacity[p])
                objective += amount * C[indices[p], j]
                remaining -= amount
                rem_capacity[p] -= amount
                if remaining <= 1e-8:
                    break
            if remaining > 1e-7:
                raise AssertionError('Constructed shipping failed to meet demand')
        best = min(best, float(objective))
    return best


def polyak_original(f, q, d, C, UB, f2=None, q2=None, iterations=1000, theta=0.25):
    """Run Polyak steps from zero and return the best multiplier."""
    lam = np.zeros(len(d), dtype=float)
    best_value = -np.inf
    best_lam = lam.copy()
    best_iteration = 0
    for t in range(1, iterations + 1):
        w, g, _, _ = evaluate_original(lam, f, q, d, C, f2, q2)
        if w > best_value:
            best_value, best_lam, best_iteration = float(w), lam.copy(), t
        norm2 = float(g @ g)
        if norm2 <= 1e-12:
            break
        alpha = theta * max(0.0, UB - w) / norm2
        lam += alpha * g
    return best_value, best_lam, best_iteration


def verify_cover_milp(lam, f, q, d, C, f2=None, q2=None):
    from scipy.optimize import Bounds, LinearConstraint, milp
    costs, caps, _ = site_options(lam, f, q, d, C, f2, q2)
    m, K = costs.shape
    A = np.zeros((1 + (m if K > 1 else 0), m * K))
    A[0, :] = caps.reshape(-1)
    lower = [float(d.sum())]
    upper = [np.inf]
    if K > 1:
        for i in range(m):
            A[1 + i, i*K:(i+1)*K] = 1
            lower.append(-np.inf)
            upper.append(1.0)
    result = milp(costs.ravel(), integrality=np.ones(m*K),
                  bounds=Bounds(np.zeros(m*K), np.ones(m*K)),
                  constraints=LinearConstraint(A, np.array(lower), np.array(upper)),
                  options={'mip_rel_gap': 0.0})
    if result.status != 0:
        raise RuntimeError('Inner covering MILP did not prove optimality: ' + result.message)
    dp_value, _ = exact_cover_dp(costs, caps, d.sum())
    if not np.isclose(result.fun, dp_value, atol=1e-5):
        raise AssertionError(f'Exact DP={dp_value} differs from MILP={result.fun}')
    return True


def run_e_family(fam, seeds, ratios, iterations=1000, theta=0.25, verify_milp=False, show_sites=False):
    print(f'\n==================== FAMILY {fam} / PART 2(e) ====================')
    print(f"{'seed':>4} {'r':>2} {'model':>6} | {'w(lambda*)':>12} {'w_cover(lambda*)':>17} {'increase':>12} {'UB':>12} | {'t*':>4}")
    print('-' * 91)
    results = []
    for seed in seeds:
        for ratio in ratios:
            inst = family(fam, ratio=ratio, seed=seed)
            f, q, d, C, f2, q2 = instance_arrays(inst)
            for track_c in (False, True):
                name = 'CFL-C' if track_c else 'CFL'
                modules = (f2, q2) if track_c else (None, None)
                source = 'Part 2(c) feasible IP cost' if (fam, seed, ratio, name) in REPORTED_PRIMAL_UB else 'constructed feasible solution'
                UB = REPORTED_PRIMAL_UB.get((fam, seed, ratio, name))
                if UB is None:
                    UB = primal_upper_bound(f, q, d, C, *modules)
                start = time.perf_counter()
                w, lam_star, best_iter = polyak_original(f, q, d, C, UB, *modules,
                                                          iterations=iterations, theta=theta)
                # (e) Evaluate the cover at the best multiplier from the relaxation without it.
                new_w, _, y, _ = evaluate_with_cover(lam_star, f, q, d, C, *modules)
                if verify_milp:
                    verify_cover_milp(lam_star, f, q, d, C, *modules)
                if new_w < w - 1e-5 or new_w > UB + 1e-5:
                    raise AssertionError('Invalid Lagrangian bound inequality')
                selected_capacity = float((y * (np.column_stack((q, q2)) if track_c else q[:, None])).sum())
                if selected_capacity < d.sum() - 1e-8:
                    raise AssertionError('Coverage constraint not satisfied')
                display_increase = round(round(new_w, 2) - round(w, 2), 2)
                small_sites = [int(inst['I'][i]) for i in np.flatnonzero(y[:, 0])]
                large_sites = [int(inst['I'][i]) for i in np.flatnonzero(y[:, 1])] if track_c else []
                row = dict(family=fam, seed=seed, ratio=ratio, model=name,
                           iterations=iterations, theta=theta, best_iteration=best_iter,
                           original_LB=w, knapsack_LB=new_w,
                           improvement=new_w - w, improvement_display=display_increase,
                           primal_UB=UB, upper_bound_source=source,
                           selected_capacity=selected_capacity, demand=float(d.sum()),
                           open_small=len(small_sites), open_large=len(large_sites),
                           open_small_sites=" ".join(map(str, small_sites)),
                           open_large_sites=" ".join(map(str, large_sites)),
                           exact_knapsack=True, milp_checked=verify_milp,
                           seconds=time.perf_counter()-start)
                results.append(row)
                print(f'{seed:4d} {ratio:2d} {name:>6} | {w:12.2f} {new_w:17.2f} {display_increase:+12.2f} {UB:12.2f} | {best_iter:4d}', flush=True)
                if show_sites:
                    print(f'   Exact knapsack opening vector: small/base={small_sites} large={large_sites}; selected capacity={selected_capacity:.0f} >= demand={d.sum():.0f}')
    return results


def run_d(args, evaluate=run_instance):
    directory = Path(__file__).resolve().parent
    license_file = directory / "gurobi.lic"
    if license_file.is_file():
        os.environ.setdefault("GRB_LICENSE_FILE", str(license_file))
    cases = (("S", 201, 2), ("L", 203, 8)) if args.representative else product(
        ("S", "L"), (201, 202, 203), (2, 4, 8)
    )
    rows = []
    for fam, seed, ratio in cases:
        rows.append(evaluate(fam, seed, ratio))
        print(f"Completed {fam}, seed {seed}, ratio {ratio}", flush=True)
    filename = "Team2_Part2d_representative.csv" if args.representative else "Team2_Part2d_results.csv"
    with (directory / filename).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {directory / filename}")


def run_e(args):
    rows = []
    if args.all:
        for fam in ('S', 'L'):
            rows.extend(run_e_family(fam, (201, 202, 203), (2, 4, 8), args.iterations, args.theta, args.verify_milp, args.show_sites))
    else:
        rows.extend(run_e_family('S', (201,), (2,), args.iterations, args.theta, args.verify_milp, args.show_sites))
        rows.extend(run_e_family('L', (203,), (8,), args.iterations, args.theta, args.verify_milp, args.show_sites))

    with open(args.output, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nSaved {len(rows)} cases to {args.output}')


def main():
    parser = argparse.ArgumentParser(description="Team 2 facility location experiments")
    subparsers = parser.add_subparsers(dest="part")
    subparsers.add_parser("c", help="compare subgradient, LP, LP+ and IP bounds")
    d_parser = subparsers.add_parser("d", help="Track C hull and warm-start comparison")
    d_parser.add_argument("--representative", action="store_true", help="only S/201/2 and L/203/8")
    e_parser = subparsers.add_parser("e", help="fixed-multiplier covering knapsack comparison")
    e_parser.add_argument("--all", action="store_true", help="run all 36 cases (default: four)")
    e_parser.add_argument("--iterations", "-T", type=int, default=1000)
    e_parser.add_argument("--theta", type=float, default=0.25)
    e_parser.add_argument("--verify-milp", action="store_true", help="cross-check with SciPy MILP")
    e_parser.add_argument("--show-sites", action="store_true")
    e_parser.add_argument("--output", default="Team2_Part2e_results.csv")
    args = parser.parse_args()
    if args.part == "d":
        run_d(args)
    elif args.part == "e":
        if args.iterations < 1 or not (0 < args.theta <= 2):
            e_parser.error("Use iterations >= 1 and 0 < theta <= 2")
        run_e(args)
    else:
        start = time.time()
        run_family("S", time_limit=60)
        run_family("L", time_limit=120)
        print(f"\nPart 2(c) comparison table and consistency checks completed in {time.time() - start:.1f}s.")


if __name__ == "__main__":
    main()
