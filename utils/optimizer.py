from ortools.linear_solver import pywraplp
import pandas as pd


def solve_knapsack(df: pd.DataFrame, budget: float, min_ratio: float = 0.75) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    if df.empty:
        return df

    solver = pywraplp.Solver.CreateSolver("CBC_MIXED_INTEGER_PROGRAMMING")
    if solver is None:
        raise RuntimeError("Gagal membuat solver OR-Tools.")

    n = len(df)
    x_vars = [solver.IntVar(0, 1, f"x_{i}") for i in range(n)]

    for i, row in df.iterrows():
        if row["Premi Aktual"] < 0:
            solver.Add(x_vars[i] == 0)

    objective = solver.Objective()
    for i, row in df.iterrows():
        objective.SetCoefficient(x_vars[i], int(row["Risk Score"]))
    objective.SetMaximization()

    budget_constraint = solver.Sum([x_vars[i] * float(df.at[i, "Premi Aktual"]) for i in range(n)])
    solver.Add(budget_constraint <= float(budget))
    solver.Add(budget_constraint >= float(budget) * float(min_ratio))

    status = solver.Solve()
    if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
        selected_indices = [i for i in range(n) if x_vars[i].solution_value() > 0.5]
        return df.iloc[selected_indices].reset_index(drop=True)

    return df.reset_index(drop=True)
