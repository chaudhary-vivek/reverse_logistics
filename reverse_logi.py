# %%
# pip install pulp
import pulp
import math
from itertools import product
from problem import *

# %%
# --- Sets ---
recyclers = range(1, 13)     # 12 recyclers
products = range(1, 6)       # 5 product types

# --- Parameters from Tables 1 and 2 ---

# Recycling cost RC[i,p]
RC = {
    1:[29,23,29,27,29],
    2:[23,29,23,22,21],
    3:[28,23,24,29,30],
    4:[22,23,29,30,28],
    5:[22,25,25,30,27],
    6:[28,30,28,30,22],
    7:[20,20,26,27,20],
    8:[26,28,24,24,29],
    9:[22,25,24,23,29],
    10:[27,25,20,29,23],
    11:[30,24,23,21,26],
    12:[23,26,30,26,22]
}

# Waste rate W[i,p]
W = {
    1:[0.13,0.29,0.23,0.25,0.13],
    2:[0.25,0.15,0.25,0.25,0.23],
    3:[0.20,0.21,0.23,0.20,0.20],
    4:[0.10,0.29,0.11,0.21,0.10],
    5:[0.12,0.12,0.25,0.22,0.24],
    6:[0.27,0.26,0.23,0.29,0.19],
    7:[0.12,0.20,0.24,0.30,0.18],
    8:[0.17,0.25,0.13,0.23,0.18],
    9:[0.10,0.22,0.19,0.15,0.22],
    10:[0.29,0.11,0.26,0.26,0.23],
    11:[0.26,0.21,0.20,0.11,0.17],
    12:[0.26,0.24,0.19,0.13,0.16]
}

# Recovery time RT[i,p]
RT = {
    1:[114,89,92,103,81],
    2:[84,112,112,99,118],
    3:[100,95,92,94,82],
    4:[83,92,112,108,112],
    5:[87,114,106,94,81],
    6:[93,106,92,80,93],
    7:[119,87,95,120,100],
    8:[110,106,85,92,104],
    9:[110,89,112,115,115],
    10:[90,108,83,91,93],
    11:[96,97,97,83,99],
    12:[112,112,101,86,112]
}

# Recycler capacity C[i]
C = {1:900, 2:750, 3:750, 4:750, 5:800, 6:790,
     7:780, 8:740, 9:870, 10:730, 11:860, 12:720}

# Demand D[p] and retrieval rate RR[p]
D = {1:1900, 2:2100, 3:1500, 4:1200, 5:1600}
RR = {1:0.6, 2:0.5, 3:0.5, 4:0.5, 5:0.55}



# %%
# ---------- Helpers ----------
def _get_coef(table, i, p, products_list):
    """
    Accepts either:
      table[(i,p)]  or  table[i][k] where k is 0-based index of p in products_list.
    """
    if (i, p) in table:  # (i,p)-keyed dict
        return table[(i, p)]
    if i in table:
        row = table[i]
        # If row is dict keyed by product labels
        if isinstance(row, dict) and p in row:
            return row[p]
        # If row is list aligned with products order
        if hasattr(row, "__getitem__"):
            try:
                k = products_list.index(p)  # works for any hashable p
                return row[k]
            except ValueError:
                pass
    raise KeyError(f"Coefficient not found for ({i}, {p}) in given table")

# ---------- Core builder with your X,Z, f1,f2,f3 and constraints ----------
def build_problem(eps2=None, eps3=None, augmented=False, rho=1e-6):
    m = pulp.LpProblem("epsilon_constraint_3obj_recycling", pulp.LpMinimize)

    # --- Variables (your structure) ---
    X = pulp.LpVariable.dicts(
        "X",
        ((i, p) for i in recyclers for p in products),
        lowBound=0,
        cat="Integer"       # change to "Continuous" if volumes can be fractional
    )
    Z = pulp.LpVariable.dicts(
        "Z",
        (i for i in recyclers),
        lowBound=0, upBound=1, cat="Binary"
    )

    # --- Objectives (your symbolic forms) ---
    f1 = pulp.lpSum(_get_coef(RC, i, p, products) * X[(i, p)] for i in recyclers for p in products)  # recycling cost
    f2 = pulp.lpSum(_get_coef(W,  i, p, products) * X[(i, p)] for i in recyclers for p in products)  # waste rate * vol
    f3 = pulp.lpSum(_get_coef(RT, i, p, products) * X[(i, p)] for i in recyclers for p in products)  # time * vol

    # --- Base constraints (your constraints) ---

    # Demand satisfaction for each product p:
    # all assigned volume across recyclers must meet required recycled volume RR[p]*D[p]
    for p in products:
        m += pulp.lpSum(X[(i, p)] for i in recyclers) >= RR[p] * D[p], f"Demand_{p}"

    # Capacity linking: sum_p X[i,p] <= C[i] * Z[i]
    for i in recyclers:
        m += pulp.lpSum(X[(i, p)] for p in products) <= C[i] * Z[i], f"Capacity_{i}"

    # --- ε-constraint setup ---
    if not augmented:
        if eps2 is not None:
            m += f2 <= eps2, "eps2_cap"
        if eps3 is not None:
            m += f3 <= eps3, "eps3_cap"
        m.setObjective(f1)
    else:
        # AUGMECON to reduce weak Pareto points
        s2 = pulp.LpVariable("s2", lowBound=0)
        s3 = pulp.LpVariable("s3", lowBound=0)
        if eps2 is not None:
            m += f2 - s2 <= eps2, "eps2_cap_aug"
        if eps3 is not None:
            m += f3 - s3 <= eps3, "eps3_cap_aug"
        m.setObjective(f1 + rho * (s2 + s3))

    return m, (X, Z), (f1, f2, f3)

# ---------- The rest of the ε-constraint machinery (unchanged except I/O) ----------
def solve_single_objective(which=1):
    m, (X, Z), (f1, f2, f3) = build_problem(eps2=None, eps3=None)
    m.setObjective({1: f1, 2: f2, 3: f3}[which])
    status = m.solve(pulp.PULP_CBC_CMD(msg=False))
    stat = pulp.LpStatus[status]
    return {
        "status": stat,
        "f1": pulp.value(f1),
        "f2": pulp.value(f2),
        "f3": pulp.value(f3),
        "X": {k: v.value() for k, v in X.items()},
        "Z": {i: Z[i].value() for i in recyclers}
    }

def payoff_bounds3():
    s1 = solve_single_objective(1)
    s2 = solve_single_objective(2)
    s3 = solve_single_objective(3)
    if not all(s["status"] == "Optimal" for s in (s1, s2, s3)):
        raise RuntimeError("Payoff-table solves not optimal.")

    L2 = s2["f2"]; L3 = s3["f3"]
    U2 = max(s1["f2"], s2["f2"], s3["f2"])
    U3 = max(s1["f3"], s2["f3"], s3["f3"])
    anchors = {"f1min": s1, "f2min": s2, "f3min": s3}
    return (L2, U2, L3, U3), anchors

def solve_for_eps_pair(eps2, eps3, augmented=False, rho=1e-6):
    m, (X, Z), (f1, f2, f3) = build_problem(eps2=eps2, eps3=eps3,
                                            augmented=augmented, rho=rho)
    status = m.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        return None
    sol = dict(
        eps2=eps2, eps3=eps3,
        f1=pulp.value(f1), f2=pulp.value(f2), f3=pulp.value(f3),
        X={k: X[k].value() for k in X},
        Z={i: Z[i].value() for i in recyclers}
    )
    sol["tight2"] = abs(sol["f2"] - eps2) <= 1e-6
    sol["tight3"] = abs(sol["f3"] - eps3) <= 1e-6
    return sol

def is_dominated_3d(p, others, tol=1e-9):
    for q in others:
        if q is p: 
            continue
        if (q["f1"] <= p["f1"] + tol and
            q["f2"] <= p["f2"] + tol and
            q["f3"] <= p["f3"] + tol and
           (q["f1"] <  p["f1"] - tol or
            q["f2"] <  p["f2"] - tol or
            q["f3"] <  p["f3"] - tol)):
            return True
    return False

def sweep3(n2=15, n3=15, augmented=False, rho=1e-6):
    (L2, U2, L3, U3), anchors = payoff_bounds3()
    if U2 < L2: L2, U2 = U2, L2
    if U3 < L3: L3, U3 = U3, L3

    grid2 = [L2 + i*(U2-L2)/max(1, n2-1) for i in range(max(1, n2))]
    grid3 = [L3 + j*(U3-L3)/max(1, n3-1) for j in range(max(1, n3))]

    sols = []
    for eps2, eps3 in product(grid2, grid3):
        s = solve_for_eps_pair(eps2, eps3, augmented=augmented, rho=rho)
        if s:
            sols.append(s)

    pareto = [p for p in sols if not is_dominated_3d(p, sols)]
    pareto.sort(key=lambda d: (d["f1"], d["f2"], d["f3"]))
    return dict(bounds=(L2,U2,L3,U3), anchors=anchors, solutions=sols, pareto=pareto)

# ---------- (Optional) compact reporting tailored to X/Z ----------
def _nz_flows(flow_dict, tol=1e-7):
    return {k: v for k, v in flow_dict.items() if v is not None and v > tol}

def print_solution(title, s, max_flows=10):
    if not s:
        print(f"{title}: <no solution>"); return
    print(f"{title}: f1={s['f1']:.6g}, f2={s['f2']:.6g}, f3={s['f3']:.6g} | "
          f"tight2={s['tight2']} tight3={s['tight3']}")
    open_sites = [i for i,v in s["Z"].items() if v and v > 0.5]
    print("  Open recyclers Z=1:", open_sites if open_sites else "None")
    flows = sorted(_nz_flows(s["X"]).items(), key=lambda kv: -kv[1])
    print(f"  Top flows X[i,p] (up to {max_flows}):")
    for (i,p), v in flows[:max_flows]:
        print(f"    X[{i},{p}] = {v:.6g}")




# %%
out = sweep3(n2=40, n3=40, augmented=False, rho=1e-5)
L2, U2, L3, U3 = out["bounds"]
print(f"ε2 in [{L2:.6g}, {U2:.6g}] ; ε3 in [{L3:.6g}, {U3:.6g}]")
print(f"Found {len(out['solutions'])} feasible points; Pareto = {len(out['pareto'])}")

# Show a couple of representative solutions
if out["pareto"]:
    print_solution("Best lexicographic Pareto", min(out["pareto"], key=lambda p: (p["f1"], p["f2"], p["f3"])))
    # Closest to ideal in normalized sense (quick demo)
    keys = ["f1","f2","f3"]
    mins = {k:min(out["solutions"], key=lambda d:d[k])[k] for k in keys}
    maxs = {k:max(out["solutions"], key=lambda d:d[k])[k] for k in keys}
    def norm(v,k): 
        rng = maxs[k]-mins[k]
        return 0 if rng==0 else (v-mins[k])/rng
    best_utopia = min(out["pareto"], key=lambda p: sum(norm(p[k],k)**2 for k in keys)**0.5)
    print_solution("Closest-to-ideal Pareto", best_utopia)


