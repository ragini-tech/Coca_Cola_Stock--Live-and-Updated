import os
from typing import Tuple

import numpy as np
import pandas as pd


# Try to resolve project root robustly (works when launched from other CWDs)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))

DEFAULT_HISTORY_CANDIDATES = [
	os.path.join(os.getcwd(), "Coca-Cola_stock_history.csv"),
	os.path.join(_PROJECT_ROOT, "Coca-Cola_stock_history.csv"),
]
DEFAULT_INFO_CANDIDATES = [
	os.path.join(os.getcwd(), "Coca-Cola_stock_info.csv"),
	os.path.join(_PROJECT_ROOT, "Coca-Cola_stock_info.csv"),
]


def _resolve_first_existing(candidates: list[str]) -> str:
	for p in candidates:
		if os.path.exists(p):
			return p
	raise FileNotFoundError(f"File not found. Tried: {candidates}")


def load_history_csv(path: str | None = None) -> pd.DataFrame:
	"""Load historical stock data from CSV and ensure expected schema.

	Expected columns: Date, Open, High, Low, Close, Volume, Dividends, StockSplits
	"""
	csv_path = path or _resolve_first_existing(DEFAULT_HISTORY_CANDIDATES)
	df = pd.read_csv(csv_path)

	# Normalize column names
	df.columns = [str(c).strip() for c in df.columns]

	if "Date" not in df.columns:
		# Try common alternatives
		date_col = next((c for c in df.columns if c.lower() == "date"), None)
		if date_col is None:
			raise ValueError("CSV must contain a 'Date' column")
		df.rename(columns={date_col: "Date"}, inplace=True)

	# Parse dates and sort
	df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
	df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

	# Ensure numeric types for price/volume fields if present
	for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "StockSplits"]:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors="coerce")

	return df


def load_info_csv(path: str | None = None) -> pd.DataFrame:
	"""Load stock info CSV (static metadata or fundamentals)."""
	csv_path = path or _resolve_first_existing(DEFAULT_INFO_CANDIDATES)
	df = pd.read_csv(csv_path)
	df.columns = [str(c).strip() for c in df.columns]
	return df


def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
	"""Handle missing values and obvious anomalies.

	Strategy:
	- Forward-fill then back-fill for price/volume/dividend/split columns
	- Only drop rows where ALL critical prices are NaN (more lenient)
	"""
	df = df.copy()
	# Normalize column names to avoid hidden whitespace/casing issues
	df.columns = [str(c).strip() for c in df.columns]

	numeric_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "StockSplits"] if c in df.columns]

	# Forward/back fill for numeric columns
	if numeric_cols:
		df[numeric_cols] = df[numeric_cols].ffill().bfill()

	# More lenient: Only drop rows where ALL critical prices are NaN
	critical = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
	if critical:
		# Keep rows where at least one critical price is not NaN
		mask = df[critical].notna().any(axis=1)
		df = df.loc[mask]

	# Ensure non-negative volume
	if "Volume" in df.columns:
		df.loc[df["Volume"] < 0, "Volume"] = np.nan
		df["Volume"] = df["Volume"].ffill().bfill()

	return df.reset_index(drop=True)


def train_test_time_split(df: pd.DataFrame, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Time-based split (no shuffling)."""
	if not 0.0 < test_ratio < 1.0:
		raise ValueError("test_ratio must be between 0 and 1")
	n = len(df)
	split_idx = int(n * (1 - test_ratio))
	train_df = df.iloc[:split_idx].copy()
	test_df = df.iloc[split_idx:].copy()
	return train_df, test_df
