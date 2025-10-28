from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


MODEL_PATH = "models/random_forest.pkl"


@dataclass
class RFConfig:
	n_estimators: int = 300
	max_depth: int | None = None
	random_state: int = 42
	n_jobs: int = -1


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, config: RFConfig = RFConfig()) -> RandomForestRegressor:
	model = RandomForestRegressor(
		n_estimators=config.n_estimators,
		max_depth=config.max_depth,
		random_state=config.random_state,
		n_jobs=config.n_jobs,
	)
	model.fit(X_train, y_train)
	return model


def evaluate_regression(model: RandomForestRegressor, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
	preds = model.predict(X)
	mae = float(mean_absolute_error(y, preds))
	rmse = float(np.sqrt(mean_squared_error(y, preds)))
	r2 = float(r2_score(y, preds))
	return {"MAE": mae, "RMSE": rmse, "R2": r2}


def save_model(model: RandomForestRegressor, path: str = MODEL_PATH) -> None:
	import os

	os.makedirs(os.path.dirname(path), exist_ok=True)
	joblib.dump(model, path)


def load_model(path: str = MODEL_PATH) -> RandomForestRegressor:
	return joblib.load(path)
