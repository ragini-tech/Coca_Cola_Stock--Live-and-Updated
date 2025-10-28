from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass
class FeatureConfig:
	moving_average_windows: List[int] = (20, 50)
	volatility_window: int = 20
	target_shift: int = -1  # predict next-day Close by default


def add_moving_averages(df: pd.DataFrame, windows: List[int]) -> pd.DataFrame:
	df = df.copy()
	for w in windows:
		df[f"MA_{w}"] = df["Close"].rolling(window=w, min_periods=max(1, int(w * 0.6))).mean()
	return df


def add_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["Return"] = df["Close"].pct_change()
	return df


def add_rolling_volatility(df: pd.DataFrame, window: int) -> pd.DataFrame:
	df = df.copy()
	df["Volatility"] = df["Return"].rolling(window=window, min_periods=max(1, int(window * 0.6))).std()
	return df


def build_features(df: pd.DataFrame, config: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
	if "Close" not in df.columns:
		raise ValueError("DataFrame must contain 'Close' column")

	feats = df.copy()
	feats = add_moving_averages(feats, list(config.moving_average_windows))
	feats = add_daily_returns(feats)
	feats = add_rolling_volatility(feats, config.volatility_window)

	# Potentially useful additional features
	for col in ["Open", "High", "Low", "Volume"]:
		if col in feats.columns:
			feats[f"{col}_chg"] = feats[col].pct_change()

	# Target: next-day close by default
	feats["Target_Close"] = feats["Close"].shift(config.target_shift)

	# Drop rows with NaNs created by rolling/shift
	feats = feats.dropna().reset_index(drop=True)
	return feats


def build_features_inference(df: pd.DataFrame, config: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
	"""Build features for inference on the most recent available row.

	This mirrors `build_features` but does NOT create `Target_Close` and
	does NOT drop the last row due to the target shift. It only drops rows
	that are NaN because of rolling computations so that the last row
	(remost recent day) is kept for prediction.
	"""
	if "Close" not in df.columns:
		raise ValueError("DataFrame must contain 'Close' column")

	feats = df.copy()
	feats = add_moving_averages(feats, list(config.moving_average_windows))
	feats = add_daily_returns(feats)
	feats = add_rolling_volatility(feats, config.volatility_window)

	for col in ["Open", "High", "Low", "Volume"]:
		if col in feats.columns:
			feats[f"{col}_chg"] = feats[col].pct_change()

	# Drop rows made NaN by rolling/pct_change but keep the latest row
	feature_cols = [c for c in feats.columns if c != "Date"]
	feats = feats.dropna(subset=feature_cols).reset_index(drop=True)
	return feats


def get_feature_target_arrays(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
	feature_cols = [c for c in df.columns if c not in ["Date", "Target_Close"]]
	X = df[feature_cols].copy()
	y = df["Target_Close"].copy()
	return X, y
