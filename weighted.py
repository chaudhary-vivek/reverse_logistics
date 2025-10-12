
from pyomo.environ import *


recyclers = range(1, 13)     # 12 recyclers
products = range(1, 6)       # 5 product types

# --- Parameters (from your file) ---
RC = {
    1:[29,23,29,27,29], 2:[23,29,23,22,21], 3:[28,23,24,29,30], 4:[22,23,29,30,28],
    5:[22,25,25,30,27], 6:[28,30,28,30,22], 7:[20,20,26,27,20], 8:[26,28,24,24,29],
    9:[22,25,24,23,29], 10:[27,25,20,29,23], 11:[30,24,23,21,26], 12:[23,26,30,26,22]
}
W = {
    1:[0.13,0.29,0.23,0.25,0.13], 2:[0.25,0.15,0.25,0.25,0.23], 3:[0.20,0.21,0.23,0.20,0.20],
    4:[0.10,0.29,0.11,0.21,0.10], 5:[0.12,0.12,0.25,0.22,0.24], 6:[0.27,0.26,0.23,0.29,0.19],
    7:[0.12,0.20,0.24,0.30,0.18], 8:[0.17,0.25,0.13,0.23,0.18], 9:[0.10,0.22,0.19,0.15,0.22],
    10:[0.29,0.11,0.26,0.26,0.23], 11:[0.26,0.21,0.20,0.11,0.17], 12:[0.26,0.24,0.19,0.13,0.16]
}
RT = {
    1:[114,89,92,103,81], 2:[84,112,112,99,118], 3:[100,95,92,94,82],
    4:[83,92,112,108,112], 5:[87,114,106,94,81], 6:[93,106,92,80,93],
    7:[119,87,95,120,100], 8:[110,106,85,92,104], 9:[110,89,112,115,115],
    10:[90,108,83,91,93], 11:[96,97,97,83,99], 12:[112,112,101,86,112]
}
C = {1:900, 2:750, 3:750, 4:750, 5:800, 6:790, 7:780, 8:740, 9:870, 10:730, 11:860, 12:720}
D = {1:1900, 2:2100, 3:1500, 4:1200, 5:1600}
RR = {1:0.6, 2:0.5, 3:0.5, 4:0.5, 5:0.55}


# --- Model ---
model = ConcreteModel()

# Decision variables
model.X = Var(recyclers, products, domain=NonNegativeReals)
model.Z = Var(recyclers, domain=Binary)

# --- Objective functions ---
def f1_rule(m):  # Recycling cost
    return sum(RC[i][p-1]*m.X[i,p] for i in recyclers for p in products)
def f2_rule(m):  # Waste
    return sum(W[i][p-1]*m.X[i,p] for i in recyclers for p in products)
def f3_rule(m):  # Recovery time
    return sum(RT[i][p-1]*m.X[i,p] for i in recyclers for p in products)

# Define weighted sum (equal weights 0.33 each)
model.obj = Objective(
    expr = 0.33*f1_rule(model) + 0.33*f2_rule(model) + 0.33*f3_rule(model),
    sense = minimize
)

# --- Constraints ---
# Demand satisfaction
def demand_rule(m, p):
    return sum(m.X[i,p] for i in recyclers) >= RR[p]*D[p]
model.demand_con = Constraint(products, rule=demand_rule)

# Capacity linking constraint
def capacity_rule(m, i):
    return sum(m.X[i,p] for p in products) <= C[i]*m.Z[i]
model.capacity_con = Constraint(recyclers, rule=capacity_rule)

# --- Solve ---
solver = SolverFactory('glpk')
results = solver.solve(model, tee=False)

# --- Output ---
print("\n===== Optimal Solution =====")
for i in recyclers:
    for p in products:
        val = model.X[i,p].value
        if val > 0:
            print(f"Recycler {i}, Product {p} -> {val:.2f}")
print(f"\nWeighted Objective Value = {value(model.obj):.2f}")
print(f"\nObjective 1 Value = {value(f1_rule(model)):.2f}")
print(f"\nObjective 2 Value = {value(f2_rule(model)):.2f}")
print(f"\nObjective 3 Value = {value(f3_rule(model)):.2f}")




