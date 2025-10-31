from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .data import load_public_retail_dataset, get_catalog_and_costs
from .demand import make_price_bands, predict_demand_for_bands, fit_simple_elasticity, build_gb_demand_model
from .optimizer import optimize_prices


def run_scenario(
	 method: str = "elasticity",
	 num_bands: int = 5,
	 band_width: float = 0.1,
	 stock_multiplier: float = 1.0,
	 cross_effects: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
	 df = load_public_retail_dataset()
	 catalog = get_catalog_and_costs(df)
	 bands = make_price_bands(catalog, num_bands=num_bands, band_width=band_width)

	 if method == "elasticity":
		 dem = predict_demand_for_bands(df, catalog, bands, method="elasticity")
	 else:
		 dem = predict_demand_for_bands(df, catalog, bands, method="gbdt")

	 # Stock limits: heuristic based on historical median demand per product
	 base_demand = (
		 df.groupby("product_id").agg(q=("quantity", "median")).fillna(10)
		 .reset_index().rename(columns={"q": "stock"})
	 )
	 base_demand["stock"] = (base_demand["stock"] * max(1.0, stock_multiplier)).clip(5, 500)

	 return optimize_prices(
		 catalog=catalog,
		 band_demands=dem,
		 stock_limits=base_demand,
		 cross_effects=cross_effects,
	 )


def compare_scenarios(
	 a_kwargs: Dict,
	 b_kwargs: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], Dict[str, float]]:
	 sel_a, kpi_a = run_scenario(**a_kwargs)
	 sel_b, kpi_b = run_scenario(**b_kwargs)
	 return sel_a, sel_b, kpi_a, kpi_b


