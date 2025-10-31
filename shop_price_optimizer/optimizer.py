from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pulp


def optimize_prices(
	 catalog: pd.DataFrame,
	 band_demands: pd.DataFrame,
	 stock_limits: Optional[pd.DataFrame] = None,
	 cross_effects: Optional[pd.DataFrame] = None,
	 solver: str = "ortools",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
	 """
	 MILP with discrete price bands:
	 - Variables x[p,b] in {0,1}: select one band per product
	 - Objective: maximize sum_p,b (price[p,b] - unit_cost[p]) * demand[p,b] * x[p,b]
	 - Inventory: sum_b demand[p,b] * x[p,b] <= stock[p] (if provided)
	 - Cannibalization (optional, approximate):
	   For pairs (i,j) with coeff c_ij in [0,1], enforce
	   sum_b demand[i,b] x[i,b] + c_ij * sum_b demand[j,b] x[j,b] <= cap[i,j]
	   where cap[i,j] defaults to base_demand[i] + c_ij * base_demand[j]
	 """
	 required_catalog_cols = {"product_id", "unit_cost"}
	 if not required_catalog_cols.issubset(catalog.columns):
		 raise ValueError(f"catalog missing columns: {required_catalog_cols - set(catalog.columns)}")
	 required_band_cols = {"product_id", "band", "price", "demand"}
	 if not required_band_cols.issubset(band_demands.columns):
		 raise ValueError("band_demands must include product_id, band, price, demand")

	 products = catalog["product_id"].tolist()
	 bands = sorted(band_demands["band"].unique().tolist())

	 # Build lookup tables
	 demand_map: Dict[Tuple[str, int], float] = {
		 (r.product_id, int(r.band)): float(r.demand)
		 for r in band_demands.itertuples()
	 }
	 price_map: Dict[Tuple[str, int], float] = {
		 (r.product_id, int(r.band)): float(r.price)
		 for r in band_demands.itertuples()
	 }
	 cost_map: Dict[str, float] = {
		 r.product_id: float(r.unit_cost) for r in catalog.itertuples()
	 }
	 stock_map: Dict[str, float] = {}
	 if stock_limits is not None and {"product_id", "stock"}.issubset(stock_limits.columns):
		 stock_map = {r.product_id: float(r.stock) for r in stock_limits.itertuples()}

	 # Problem definition
	 prob = pulp.LpProblem("PriceBandOptimization", sense=pulp.LpMaximize)

	 # Decision variables
	 x = pulp.LpVariable.dicts("x", ((p, b) for p in products for b in bands), lowBound=0, upBound=1, cat=pulp.LpBinary)

	 # Objective: maximize gross margin
	 prob += pulp.lpSum(
		 (price_map[(p, b)] - cost_map[p]) * demand_map[(p, b)] * x[(p, b)]
		 for p in products
		 for b in bands
	 )

	 # One band per product
	 for p in products:
		 prob += pulp.lpSum(x[(p, b)] for b in bands) == 1, f"one_band_{p}"

	 # Inventory constraints (optional)
	 for p in products:
		 if p in stock_map:
			 prob += (
				 pulp.lpSum(demand_map[(p, b)] * x[(p, b)] for b in bands)
				 <= stock_map[p]
			 ), f"stock_{p}"

	 # Cannibalization constraints (approximate, optional)
	 if cross_effects is not None and not cross_effects.empty:
		 # Expect columns: i, j, coef, cap (cap optional)
		 for r in cross_effects.itertuples():
			 i = getattr(r, "i")
			 j = getattr(r, "j")
			 coef = float(getattr(r, "coef"))
			 if i not in products or j not in products or coef <= 0:
				 continue
			 base_i = max(demand_map[(i, b)] for b in bands)
			 base_j = max(demand_map[(j, b)] for b in bands)
			 cap = float(getattr(r, "cap", base_i + coef * base_j))
			 prob += (
				 pulp.lpSum(demand_map[(i, b)] * x[(i, b)] for b in bands)
				 + coef * pulp.lpSum(demand_map[(j, b)] * x[(j, b)] for b in bands)
				 <= cap
			 ), f"cann_{i}_{j}"

	 # Select solver
	 if solver == "ortools":
		 pulp_solver = pulp.PULP_CBC_CMD(msg=False)
	 else:
		 pulp_solver = pulp.PULP_CBC_CMD(msg=False)

	 prob.solve(pulp_solver)

	 status = pulp.LpStatus[prob.status]
	 selected = []
	 for p in products:
		 for b in bands:
			 if pulp.value(x[(p, b)]) > 0.5:
				 selected.append({
					"product_id": p,
					"band": b,
					"price": price_map[(p, b)],
					"demand": demand_map[(p, b)],
					"gm": (price_map[(p, b)] - cost_map[p]) * demand_map[(p, b)],
				})

	 result = pd.DataFrame(selected)
	 kpis = {
		"status": status,
		"total_gm": float(result["gm"].sum()) if not result.empty else 0.0,
		"total_demand": float(result["demand"].sum()) if not result.empty else 0.0,
	 }
	 return result, kpis


