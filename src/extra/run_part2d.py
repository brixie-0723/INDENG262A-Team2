"""Run Part II(d) for Team 2 with NumPy, SciPy, Pyomo and gurobipy.

Run python run_part2d.py next to the team's Part 1 and Part 2 scripts.
Family S uses the original Pyomo/Gurobi builders. Family L uses HiGHS.
Time-limited integer-program incumbents and alternate optimal LP multipliers
can vary by machine and solver version.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

from cfl_data import family
from Team2_Part2 import subgradient_method as subgradient

ROOT = Path(__file__).resolve().parents[2] / "results/part2"


# Published integer optima from Table 1 of Team 2's Part 1 report.
SMALL_IP = [
    [
        57298.29,
        48868.97,
        47960.15,
        61387.94,
        51117.58,
        51352.57,
        55269.22,
        48296.20,
        47055.11,
    ],
    [
        52712.35,
        48868.97,
        47960.15,
        54929.00,
        51117.58,
        51214.98,
        52113.65,
        48296.20,
        47055.11,
    ],
]


def matrix(row, col, val, shape):
    return coo_matrix(
        (np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=shape
    ).tocsr()


def model(inst, track, plus, allowed, dummy_cost=None):
    d = np.asarray(inst["d"])
    m, n = allowed.shape
    i, j = np.where(allowed)
    a = len(i)
    x = np.arange(a)
    site = np.arange(m)
    f = [np.asarray(inst["f"])]
    capacity = [np.asarray(inst["q"])]
    if track:
        f.append(np.asarray(inst["f2"]))
        capacity.append(np.asarray(inst["q2"]))
    nreal = a + len(f) * m
    cost = np.concatenate([[inst["c"][ii, jj] for ii, jj in zip(i, j)], *f])
    upper = np.r_[np.full(a, np.inf), np.ones(len(f) * m)]
    er, ec, ev = [j], [x], [np.ones(a)]
    if dummy_cost is not None:
        cost = np.r_[cost, dummy_cost]
        upper = np.r_[upper, np.full(n, np.inf)]
        er.append(np.arange(n))
        ec.append(nreal + np.arange(n))
        ev.append(np.ones(n))
    eq = matrix(er, ec, ev, (n, len(cost)))
    r, c, v = [i], [x], [np.ones(a)]
    links = m + track * m + x
    for k, q in enumerate(capacity):
        y = a + k * m + site
        r.append(site)
        c.append(y)
        v.append(-q)
        if track:
            r.append(m + site)
            c.append(y)
            v.append(np.ones(m))
        if plus:
            r.append(links)
            c.append(y[i])
            v.append(-d[j])
    if plus:
        r.append(links)
        c.append(x)
        v.append(np.ones(a))
    rhs = np.r_[np.zeros(m), np.ones(track * m), np.zeros(a if plus else 0)]
    ine = matrix(r, c, v, (len(rhs), len(cost)))
    return cost, upper, eq, d, ine, rhs, slice(a, nreal)


def lp(inst, track, plus):
    # Omitted arcs are relaxed to an unlimited outside supplier at the cheapest
    # omitted cost. Zero outside flow certifies primal and dual optimality.
    C = np.array([[inst["c"][i, j] for j in inst["J"]] for i in inst["I"]])
    m, n = C.shape
    order = np.argsort(C, axis=0)
    counts = np.full(n, min(10, m) if plus else m)
    rank = np.argsort(order, axis=0)
    while True:
        allowed = rank < counts
        outside = np.where(
            counts < m,
            C[order[np.minimum(counts, m - 1), np.arange(n)], np.arange(n)],
            C.max() + 1e5,
        )
        cost, upper, E, d, A, b, _ = model(inst, track, plus, allowed, outside)
        res = linprog(
            cost,
            A,
            b,
            E,
            d,
            bounds=np.column_stack((np.zeros(len(cost)), upper)),
            method="highs",
        )
        assert res.success, res.message
        used = res.x[-n:] > 1e-7
        if not used.any():
            return res.fun, res.eqlin.marginals
        counts[used] = np.minimum(m, counts[used] + 10)


def ip_large(inst, track):
    # A time-limited restricted MIP gives a feasible upper bound. The outside
    # supplier is absent here, so every incumbent ships on real arcs.
    C = np.array([[inst["c"][i, j] for j in inst["J"]] for i in inst["I"]])
    allowed = np.argsort(np.argsort(C, axis=0), axis=0) < 12
    cost, upper, E, d, A, b, y = model(inst, track, True, allowed)
    integ = np.zeros(len(cost))
    integ[y] = 1
    cons = LinearConstraint(
        vstack((E, A)), np.r_[d, np.full(len(b), -np.inf)], np.r_[d, b]
    )
    res = milp(
        cost,
        integrality=integ,
        bounds=Bounds(0, upper),
        constraints=cons,
        options={"time_limit": 12, "mip_rel_gap": 0.001},
    )
    if res.x is not None and abs(res.fun - round(res.fun, 2)) < 1e-5:
        sol = res.x
        assert max(abs(E @ sol - d)) < 1e-4 and max(A @ sol - b) < 1e-4
        assert max(abs(sol[y] - np.rint(sol[y]))) < 1e-5
        return res.fun
    # All sites open is feasible. Optimize their shipments with the full graph.
    cost, upper, E, d, A, b, y = model(inst, track, False, np.ones_like(C, bool))
    lower = np.zeros(len(cost))
    lower[y.stop - len(inst["I"]) :] = 1
    res = linprog(
        cost, A, b, E, d, bounds=np.column_stack((lower, upper)), method="highs"
    )
    assert res.success
    return res.fun


def modular_hull(inst):
    """Solve the convexified two-module LP and certify it with the full oracle."""
    from scipy.sparse import csr_matrix, eye, hstack, bmat
    from Team2_Part2 import eval_track_c_lagrangian

    m, n = len(inst["I"]), len(inst["J"])
    d = np.asarray(inst["d"], float)
    C = np.array([[inst["c"][i, j] for j in inst["J"]] for i in inst["I"]])
    f = np.array(inst["f"], float)
    q = np.array(inst["q"], float)
    f2 = np.array(inst["f2"], float)
    q2 = np.array(inst["q2"], float)
    capacity = np.r_[q, q2]
    fixed = np.r_[f, f2]
    costs = np.vstack((C, C))
    _, _, _, center = subgradient(inst, True, max_iter=1800 if m == 20 else 1000)
    radius = np.ones(n)
    modes = np.arange(2 * m)

    def cutoff(profit):
        order = np.argsort(-profit, axis=1)
        cumulative = np.cumsum(d[order], axis=1)
        last = np.minimum((cumulative < capacity[:, None]).sum(axis=1), n - 1)
        value = profit[modes, order[modes, last]]
        return np.where(capacity >= d.sum(), 0, np.maximum(0, value))

    while True:
        # Within the multiplier box, greedy shipments strictly above every
        # possible cutoff fill the arc. Those below every cutoff ship zero.
        high = center + radius - costs
        low = center - radius - costs
        filled = low > cutoff(high)[:, None] + 1e-8
        possible = high >= cutoff(low)[:, None] - 1e-8
        i, j = np.where(possible & ~filled)
        a = len(i)
        x = np.arange(a)
        ones = np.ones(a)
        prefilled = filled * d
        remaining = capacity - prefilled.sum(axis=1)
        assert min(remaining) >= 0
        arc_demand = coo_matrix((ones, (j, x)), shape=(n, a)).tocsr()
        arc_capacity = coo_matrix((ones, (i, x)), shape=(2 * m, a)).tocsr()
        cap_y = coo_matrix((-remaining, (modes, modes)), shape=(2 * m, 2 * m))
        link_y = coo_matrix((-d[j], (x, i)), shape=(a, 2 * m))
        objective = np.r_[
            costs[i, j],
            fixed + (prefilled * costs).sum(axis=1),
            center + radius,
            -center + radius,
        ]
        demand = hstack((arc_demand, csr_matrix(prefilled.T), eye(n), -eye(n)))
        local = bmat(
            [[arc_capacity, cap_y], [eye(a), link_y], [None, hstack((eye(m), eye(m)))]],
            format="csr",
        )
        ine = hstack((local, csr_matrix((local.shape[0], 2 * n))))
        rhs = np.r_[np.zeros(2 * m + a), np.ones(m)]
        res = linprog(objective, ine, rhs, demand, d, bounds=(0, None), method="highs")
        assert res.success, res.message
        lam = res.eqlin.marginals
        value, _ = eval_track_c_lagrangian(lam, f, q, f2, q2, d, C, True, False)
        assert abs(res.fun - value) < 1e-5
        artificial = res.x[-2 * n :].reshape(2, n).sum(axis=0)
        if artificial.max() < 1e-7:
            # A feasible original LP point and a matching full dual value.
            return value
        radius[artificial > 1e-7] *= 2


def rounded_incumbent(inst, track, incumbent):
    """Round LP module choices, then solve transportation to verify feasible costs."""
    C = np.array([[inst["c"][i, j] for j in inst["J"]] for i in inst["I"]])
    m, n = C.shape
    allowed = np.argsort(np.argsort(C, axis=0), axis=0) < 20
    cost, upper, eq, d, ine, rhs, y = model(inst, track, True, allowed)
    res = linprog(
        cost, ine, rhs, eq, d, bounds=np.column_stack((np.zeros(len(cost)), upper))
    )
    if not res.success:
        return incumbent
    opening = np.maximum(0, res.x[y].reshape(-1, m))
    probabilities = np.vstack((np.maximum(0, 1 - opening.sum(axis=0)), opening))
    probabilities = np.cumsum(probabilities, axis=0)
    capacity = np.array([np.zeros(m), inst["q"]] + ([inst["q2"]] if track else []))
    fixed = np.array([np.zeros(m), inst["f"]] + ([inst["f2"]] if track else []))
    rng = np.random.default_rng(inst["seed"])
    seen = set()
    site = np.arange(m)
    samples = [np.full(m, p) for p in np.linspace(0.15, 0.85, 9)]
    samples += [rng.random(m) for _ in range(30)]
    for sample in samples:
        choice = (sample > probabilities[:-1]).sum(axis=0)
        caps = capacity[choice, site]
        if caps.sum() < d.sum() or choice.tobytes() in seen:
            continue
        seen.add(choice.tobytes())
        active = caps > 0
        selected = np.broadcast_to(active[:, None], C.shape)
        i, j = np.where(selected)
        arcs = np.arange(len(i))
        ones = np.ones(len(i))
        demand = coo_matrix((ones, (j, arcs)), shape=(n, len(i))).tocsr()
        supply = coo_matrix((ones, (i, arcs)), shape=(m, len(i))).tocsr()
        flow = linprog(C[i, j], supply, caps, demand, d, bounds=(0, None))
        assert flow.success and max(abs(demand @ flow.x - d)) < 1e-5
        assert max(supply @ flow.x - caps) < 1e-5 and min(flow.x) >= -1e-6
        incumbent = min(incumbent, fixed[choice, site].sum() + flow.fun)
    return incumbent


def full_ip(inst, track, incumbent, seconds=120):
    # All site-customer arcs are available. Arc upper bounds are implied for
    # integer openings, so a subset can be used to strengthen the MIP.
    C = np.array([[inst["c"][i, j] for j in inst["J"]] for i in inst["I"]])
    m, n = C.shape
    cost, upper, eq, d, ine, rhs, opening = model(
        inst, track, True, np.ones_like(C, bool)
    )
    nearby = np.argsort(np.argsort(C, axis=0), axis=0) < 12
    keep = np.r_[np.ones(m * (1 + track), bool), nearby.ravel()]
    ine, rhs = ine[keep], rhs[keep]
    integrality = np.zeros(len(cost))
    integrality[opening] = 1
    cons = LinearConstraint(
        vstack((eq, ine)), np.r_[d, np.full(len(rhs), -np.inf)], np.r_[d, rhs]
    )
    result = milp(
        cost,
        integrality=integrality,
        bounds=Bounds(0, upper),
        constraints=cons,
        options={"time_limit": seconds, "mip_rel_gap": 0, "threads": 1},
    )
    if result.x is not None and abs(result.fun - round(result.fun, 2)) < 1e-5:
        x = result.x
        assert max(abs(eq @ x - d)) < 1e-4 and max(ine @ x - rhs) < 1e-4
        assert min(x) >= -1e-5 and max(x - upper) <= 1e-5
        assert max(abs(x[opening] - np.rint(x[opening]))) < 1e-5
        incumbent = min(incumbent, result.fun)
    lower = getattr(result, "mip_dual_bound", None)
    return incumbent, lower if lower is not None and np.isfinite(lower) else -np.inf


def gurobi_small(inst, track):
    from part1 import build_cfl, build_cfl_track_c
    from cfl_model import solve

    builder = build_cfl_track_c if track else build_cfl
    plain, _, _ = solve(builder(inst, relax=True))
    plus = builder(inst, plus=True, relax=True)
    strong, _, _ = solve(plus)
    dual = np.array([plus.dual[plus.demand[j]] for j in inst["J"]])
    ip, _, _ = solve(builder(inst, plus=True), TimeLimit=60)
    return plain, strong, dual, ip


def experiment(key):
    fam, seed, ratio, track = key
    inst = family(fam, ratio, seed)
    if fam == "S":
        plain, strong, dual, ip = gurobi_small(inst, track)
    else:
        plain, _ = lp(inst, track, False)
        strong, dual = lp(inst, track, True)
    data = dict(
        family=fam,
        seed=seed,
        ratio=ratio,
        model="Track C" if track else "Base",
        lp=plain,
        lp_plus=strong,
    )
    for name, bounded in [("uncapped", False), ("capped", True)]:
        best = subgradient(
            inst, track, use_d_bound=bounded, max_iter=1800 if fam == "S" else 1000
        )[0]
        warm, first, norm, _ = subgradient(
            inst, track, use_d_bound=bounded, lam0=dual, max_iter=150
        )
        data.update(
            {
                name + "_cold_best": best,
                name + "_warm_initial": first,
                name + "_warm_best": warm,
                name + "_warm_initial_g_norm": norm,
            }
        )
    assert max(data["uncapped_cold_best"], data["uncapped_warm_best"]) <= plain + 1e-4
    assert data["capped_warm_initial"] >= strong - 1e-4
    if not track:
        assert abs(data["capped_warm_initial"] - strong) < 1e-4
    if fam == "S":
        published = SMALL_IP[track][(seed - 201) * 3 + (2, 4, 8).index(ratio)]
        assert abs(ip - published) < 0.006
    data["ip_reference"] = ip if fam == "S" else ip_large(inst, track)
    data["ip_status"] = (
        "Gurobi optimum, checked against Part 1"
        if fam == "S"
        else "feasible upper bound"
    )
    assert (
        max(data["capped_cold_best"], data["capped_warm_best"], strong)
        <= data["ip_reference"] + 0.006
    )
    data["uncapped_dual_optimum"] = plain
    data["capped_dual_optimum"] = modular_hull(inst) if track else strong
    assert (
        max(data["capped_cold_best"], data["capped_warm_best"])
        <= data["capped_dual_optimum"] + 1e-4
    )
    lower = data["capped_dual_optimum"]
    if fam == "L":
        data["ip_reference"] = rounded_incumbent(inst, track, data["ip_reference"])
        data["ip_reference"], mip_lower = full_ip(inst, track, data["ip_reference"])
        lower = max(lower, mip_lower)
        if abs(data["ip_reference"] - lower) < 1e-5:
            data["ip_status"] = "certified optimum"
    else:
        lower = ip
    assert lower <= data["ip_reference"] + 1e-4
    data["ip_lower_bound"] = lower
    return data


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product

    keys = list(product("SL", (201, 202, 203), (2, 4, 8), (0, 1)))
    with ProcessPoolExecutor(3) as pool, (ROOT / "part2d_results.csv").open(
        "w", newline=""
    ) as out:
        tasks = [pool.submit(experiment, key) for key in keys]
        base_incumbents = {}
        for idx, task in enumerate(tasks):
            data = task.result()
            instance_key = keys[idx][:3]
            if data["model"] == "Base":
                base_incumbents[instance_key] = data["ip_reference"]
            else:
                # A base solution uses only small modules and is feasible for Track C.
                data["ip_reference"] = min(
                    data["ip_reference"], base_incumbents[instance_key]
                )
                assert data["ip_lower_bound"] <= data["ip_reference"] + 1e-4
            if idx == 0:
                writer = csv.DictWriter(out, fieldnames=list(data))
                writer.writeheader()
            writer.writerow(data)
            out.flush()
            print(keys[idx], flush=True)
