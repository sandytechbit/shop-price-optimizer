import os
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import numpy as np
import requests


DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


SUPERSTORE_URL = (
	"https://raw.githubusercontent.com/selva86/datasets/master/SuperstoreSales.csv"
)
SUPERSTORE_LOCAL = DATA_DIR / "superstore.csv"


def _download_file(url: str, dest: Path, timeout_sec: int = 30) -> bool:
	try:
		resp = requests.get(url, timeout=timeout_sec)
		resp.raise_for_status()
		dest.write_bytes(resp.content)
		return True
	except Exception:
		return False


def load_public_retail_dataset(force_redownload: bool = False) -> pd.DataFrame:
	"""
	Load a public sample retail dataset. Caches to data/superstore.csv.
	Falls back to a small synthetic dataset if unavailable.
	"""
	if force_redownload or not SUPERSTORE_LOCAL.exists():
		_download_file(SUPERSTORE_URL, SUPERSTORE_LOCAL)

	if SUPERSTORE_LOCAL.exists():
		df = pd.read_csv(SUPERSTORE_LOCAL)
	else:
		df = _make_synthetic_dataset()

	return _preprocess(df)


def _make_synthetic_dataset(n_products: int = 30, n_days: int = 60) -> pd.DataFrame:
	 rng = np.random.default_rng(42)
	 product_ids = [f"P{i:03d}" for i in range(n_products)]
	 records = []
	 for d in range(n_days):
		 for pid in product_ids:
			 base_price = rng.uniform(5, 50)
			 cost = base_price * rng.uniform(0.4, 0.7)
			 price = base_price * rng.uniform(0.9, 1.1)
			 elasticity = rng.uniform(0.5, 2.0)
			 demand = max(0, rng.normal(20, 5) - elasticity * (price - base_price))
			 qty = int(max(0, np.floor(demand + rng.normal(0, 2))))
			 records.append({
				"Order Date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
				"Product ID": pid,
				"Category": f"Cat{int(pid[1:]) % 5}",
				"Sub-Category": f"Sub{int(pid[1:]) % 10}",
				"Quantity": qty,
				"Sales": price * qty,
				"Discount": rng.choice([0.0, 0.1, 0.2, 0.3], p=[0.6, 0.25, 0.1, 0.05]),
			})
	 return pd.DataFrame.from_records(records)


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
	 df = df.copy()
	 # Normalize column names commonly found in Superstore dataset
	 rename_map = {
		"Order Date": "order_date",
		"Product ID": "product_id",
		"Product Name": "product_name",
		"Category": "category",
		"Sub-Category": "sub_category",
		"Sales": "sales",
		"Quantity": "quantity",
		"Discount": "discount",
	 }
	 df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
	 if "order_date" in df.columns:
		 df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

	 # Derive unit price where possible
	 if {"sales", "quantity"}.issubset(df.columns):
		 with np.errstate(divide="ignore", invalid="ignore"):
			 df["unit_price"] = df["sales"] / df["quantity"].replace(0, np.nan)
		 df["unit_price"] = df["unit_price"].fillna(method="ffill").fillna(method="bfill")

	 # Basic cleaning
	 if "discount" in df.columns:
		 df["discount"] = df["discount"].fillna(0.0).clip(0, 0.9)

	 # Ensure required columns exist
	 for col in ["product_id", "category", "sub_category"]:
		 if col not in df.columns:
			 df[col] = df.get("product_name", "Unknown").astype(str)

	 # Drop rows without price signal
	 if "unit_price" in df.columns:
		 df = df[df["unit_price"].notna()]

	 # Create day index for time slicing
	 if "order_date" in df.columns:
		 df["day"] = df["order_date"].dt.floor("D")
	 else:
		 df["day"] = pd.Timestamp("2024-01-01")

	 return df.reset_index(drop=True)


def get_catalog_and_costs(df: pd.DataFrame) -> pd.DataFrame:
	 """
	Return per-product catalog with heuristic cost estimate.
	Cost is approximated as a fraction of historical unit_price.
	"""
	 if "unit_price" not in df.columns:
		 raise ValueError("unit_price not available in dataset")

	 catalog = (
		 df.groupby("product_id")
		 .agg(
			 category=("category", "first"),
			 sub_category=("sub_category", "first"),
			 base_price=("unit_price", "median"),
		 )
		 .reset_index()
	 )
	 rng = np.random.default_rng(7)
	 cost_fraction = rng.uniform(0.4, 0.75, size=len(catalog))
	 catalog["unit_cost"] = (catalog["base_price"] * cost_fraction).round(2)
	 return catalog

