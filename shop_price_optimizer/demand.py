from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


@dataclass
class ElasticityModel:
	 product_elasticity: Dict[str, float]
	 product_intercept: Dict[str, float]

	 def predict_quantity(self, product_id: str, price: float) -> float:
		 e = self.product_elasticity.get(product_id, 1.0)
		 a = self.product_intercept.get(product_id, 2.0)
		 # log-log: ln(q) = a - e * ln(p)  => q = exp(a) * p^{-e}
		 return float(np.exp(a) * (price ** (-e)))


def fit_simple_elasticity(df: pd.DataFrame) -> ElasticityModel:
	 """Fit per-product own-price elasticity via log-log regression.
	 Requires columns: product_id, unit_price, quantity.
	 """
	 if not {"product_id", "unit_price", "quantity"}.issubset(df.columns):
		 raise ValueError("df must include product_id, unit_price, quantity")

	 product_elasticity: Dict[str, float] = {}
	 product_intercept: Dict[str, float] = {}
	 for pid, g in df.groupby("product_id"):
		 g = g[(g["unit_price"] > 0) & (g["quantity"] > 0)]
		 if len(g) < 5:
			 continue
		 X = np.log(g["unit_price"].to_numpy()).reshape(-1, 1)
		 y = np.log(g["quantity"].to_numpy())
		 # Closed-form OLS for single regressor
		 x_mean = X.mean()
		 y_mean = y.mean()
		 num = np.sum((X[:, 0] - x_mean) * (y - y_mean))
		 den = np.sum((X[:, 0] - x_mean) ** 2) + 1e-9
		 beta = num / den  # slope
		 intercept = y_mean - beta * x_mean
		 # In log-log, slope is elasticity with negative sign
		 e = -float(beta)
		 product_elasticity[pid] = max(0.1, min(5.0, e))
		 product_intercept[pid] = float(intercept)

	 return ElasticityModel(product_elasticity, product_intercept)


def build_gb_demand_model(df: pd.DataFrame) -> Pipeline:
	 """Train a gradient-boosted demand model to predict quantity.
	 Features: unit_price, discount, category, sub_category
	 """
	 cols_needed = ["quantity", "unit_price", "discount", "category", "sub_category"]
	 for c in cols_needed:
		 if c not in df.columns:
			 df[c] = 0 if c in {"discount"} else "Unknown"

	 X = df[["unit_price", "discount", "category", "sub_category"]].copy()
	 y = df["quantity"].astype(float)

	 numeric_features = ["unit_price", "discount"]
	 categorical_features = ["category", "sub_category"]

	 pre = ColumnTransformer(
		 transformers=[
			 ("num", "passthrough", numeric_features),
			 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
		 ]
	 )

	 gb = GradientBoostingRegressor(random_state=42)
	 model = Pipeline(steps=[("pre", pre), ("gb", gb)])
	 model.fit(X, y)
	 return model


def make_price_bands(
	 catalog: pd.DataFrame,
	 num_bands: int = 5,
	 band_width: float = 0.1,
) -> pd.DataFrame:
	 """Return price bands per product around base_price.
	 band_width=0.1 => ±10% range spread across bands.
	 """
	 if "base_price" not in catalog.columns:
		 raise ValueError("catalog must include base_price")
	 rows = []
	 for _, r in catalog.iterrows():
		 pid = r["product_id"]
		 base = float(r["base_price"])
		 for b in range(num_bands):
			 frac = (b - (num_bands - 1) / 2) / ((num_bands - 1) / 2) if num_bands > 1 else 0
			 price = max(0.01, base * (1 + band_width * frac))
			 rows.append({
				"product_id": pid,
				"band": b,
				"price": round(price, 2),
			})
	 return pd.DataFrame(rows)


def predict_demand_for_bands(
	 df: pd.DataFrame,
	 catalog: pd.DataFrame,
	 bands: pd.DataFrame,
	 method: str = "elasticity",
	 gb_model: Optional[Pipeline] = None,
	 elasticity_model: Optional[ElasticityModel] = None,
) -> pd.DataFrame:
	 """Compute demand for each price band per product.

	 Returns DataFrame columns: product_id, band, price, demand
	 """
	 if method == "elasticity":
		 if elasticity_model is None:
			 elasticity_model = fit_simple_elasticity(df)
		 demands = []
		 for _, r in bands.iterrows():
			 q = elasticity_model.predict_quantity(r["product_id"], float(r["price"]))
			 demands.append(q)
		 out = bands.copy()
		 out["demand"] = np.maximum(0.0, np.array(demands))
		 return out

	 if method == "gbdt":
		 if gb_model is None:
			 gb_model = build_gb_demand_model(df)
		 # Join category features for inputs
		 bandX = bands.merge(
			 catalog[["product_id", "category", "sub_category"]],
			 on="product_id",
			 how="left",
		 )
		 bandX = bandX.rename(columns={"price": "unit_price"})
		 bandX["discount"] = 0.0
		 q = gb_model.predict(bandX[["unit_price", "discount", "category", "sub_category"]])
		 out = bands.copy()
		 out["demand"] = np.maximum(0.0, q)
		 return out

	 raise ValueError("method must be 'elasticity' or 'gbdt'")


