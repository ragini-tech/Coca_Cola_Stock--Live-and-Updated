import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
import yfinance as yf
from matplotlib import pyplot as plt

from src.data_utils import load_history_csv, load_info_csv, clean_stock_data, train_test_time_split
from src.features import FeatureConfig, build_features, build_features_inference, get_feature_target_arrays
from src.model import RFConfig, evaluate_regression, load_model, save_model, train_random_forest

st.set_page_config(page_title="Coca-Cola Stock Analysis & Prediction", layout="wide")


@st.cache_data(show_spinner=False)
def load_data():
	hist = load_history_csv()
	info = load_info_csv()
	hist = clean_stock_data(hist)
	return hist, info


def plot_price_with_ma(df: pd.DataFrame):
	# Ensure Date is datetime for plotting/serialization
	if "Date" in df.columns and not np.issubdtype(df["Date"].dtype, np.datetime64):
		df = df.copy()
		df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
	fig = px.line(df, x="Date", y=["Close"], title="Close Price Over Time")
	if "MA_20" in df.columns:
		fig.add_scatter(x=df["Date"], y=df["MA_20"], name="MA 20")
	if "MA_50" in df.columns:
		fig.add_scatter(x=df["Date"], y=df["MA_50"], name="MA 50")
	st.plotly_chart(fig, use_container_width=True)


def plot_correlation_heatmap(df: pd.DataFrame):
    # Use only numeric columns for correlation; ignore non-numeric and date columns
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty or numeric_df.shape[1] < 2:
        st.info("Not enough numeric features to compute correlation heatmap.")
        return
    corr = numeric_df.corr()
    # If correlation is all NaN (e.g., constant columns), skip plotting
    if corr.isna().all().all():
        st.info("Correlation heatmap cannot be computed because all correlations are NaN (likely constant features).")
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, cmap="viridis", ax=ax)
    st.pyplot(fig)


def prepare_featured_data(hist_df: pd.DataFrame):
	config = FeatureConfig(moving_average_windows=[20, 50], volatility_window=20, target_shift=-1)
	feats = build_features(hist_df, config)
	return feats


def train_model_pipeline(feats: pd.DataFrame, test_ratio: float, rf_params: RFConfig):
	if feats.empty:
		raise ValueError("No data available for training. Check your data source and try again.")
	
	train_df, test_df = train_test_time_split(feats, test_ratio=test_ratio)
	X_train, y_train = get_feature_target_arrays(train_df)
	X_test, y_test = get_feature_target_arrays(test_df)
	
	if len(X_train) == 0:
		raise ValueError(f"Training set is empty. Try reducing test ratio from {test_ratio:.2f} to a smaller value.")
	
	model = train_random_forest(X_train, y_train, rf_params)
	train_metrics = evaluate_regression(model, X_train, y_train)
	test_metrics = evaluate_regression(model, X_test, y_test)
	return model, train_metrics, test_metrics


def fetch_live_history(ticker: str = "KO", lookback_days: int = 400) -> pd.DataFrame:
	"""Fetch live data for predictions with better error handling."""
	try:
		# Try period-based download first
		period_fallbacks = ["1y", "2y", "5y", "max"]
		df = pd.DataFrame()
		
		for per in period_fallbacks:
			try:
				df = yf.download(ticker, period=per, interval="1d", auto_adjust=False, progress=False)
				if df is not None and not df.empty:
					break
			except Exception as e:
				continue
		
		# If still empty, try explicit date range
		if df is None or df.empty:
			end = datetime.utcnow().date()
			start = end - timedelta(days=lookback_days)
			try:
				df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=False, progress=False)
			except Exception as e:
				st.warning(f"Failed to fetch live data: {str(e)}")
				return pd.DataFrame()
		
		# Reset index so date becomes a column
		if df is None or df.empty:
			st.warning("No live data available from Yahoo Finance")
			return pd.DataFrame()
			
		df = df.reset_index()
		# Flatten MultiIndex columns if present (common from yfinance)
		if isinstance(df.columns, pd.MultiIndex):
			df.columns = df.columns.get_level_values(0)
		# Normalize column names and common Yahoo variants
		df.columns = [str(c).strip() for c in df.columns]
		st.info(f"Live raw columns: {list(df.columns)}")
		df.rename(columns={"Stock Splits": "StockSplits"}, inplace=True)
		
		# Ensure a 'Date' column exists
		if "Date" not in df.columns:
			date_col = None
			for c in df.columns:
				cl = c.lower()
				if cl in ("date", "datetime", "index"):
					date_col = c
					break
			if date_col is not None:
				df.rename(columns={date_col: "Date"}, inplace=True)
		
		# Convert to datetime if present
		if "Date" in df.columns:
			df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
		else:
			st.warning("Live data: 'Date' column missing after reset_index")
		
		# Ensure expected numeric columns exist
		expected_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
		for col in expected_cols:
			if col not in df.columns:
				df[col] = np.nan
		# If OHLC are missing but Adj Close has any values, backfill from Adj Close
		if "Adj Close" in df.columns and df["Adj Close"].notna().any():
			for _c in ["Open", "High", "Low", "Close"]:
				df[_c] = df[_c].fillna(df["Adj Close"]) 
		
		# Optional fields
		df["Dividends"] = df.get("Dividends", 0.0)
		df["StockSplits"] = df.get("StockSplits", df.get("Stock Splits", 0.0))
		
		final_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "StockSplits"]
		
		# If Date still missing or fully NaT, return empty schema
		if "Date" not in df.columns or df["Date"].isna().all():
			st.warning("Date column is missing or invalid")
			return pd.DataFrame(columns=final_cols)
		
		# Reorder/select
		df = df[[c for c in final_cols if c in df.columns]]
		df = clean_stock_data(df)
		
		if df.empty:
			st.warning("Data became empty after cleaning")
		elif len(df) < 50:  # Need enough data for moving averages
			st.warning(f"Only {len(df)} records available, may not be enough for reliable predictions")
		
		return df
		
	except Exception as e:
		st.error(f"Error fetching live data: {str(e)}")
		return pd.DataFrame()


def fetch_full_history_for_training(ticker: str = "KO", period: str = "5y") -> pd.DataFrame:
	"""Fetch yfinance history for training/EDA with a selectable period."""
	try:
		df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
		if df is None or df.empty:
			st.warning(f"No data returned for {ticker} with period {period}")
			return pd.DataFrame()
		
		df = df.reset_index()
		# Flatten MultiIndex columns if present (common from yfinance)
		if isinstance(df.columns, pd.MultiIndex):
			df.columns = df.columns.get_level_values(0)
		# Normalize column names and common Yahoo variants
		df.columns = [str(c).strip() for c in df.columns]
		st.info(f"Historical raw columns: {list(df.columns)}")
		df.rename(columns={"Stock Splits": "StockSplits"}, inplace=True)
		
		# Handle date column
		if "Date" not in df.columns:
			# Fallback if index is not named Date
			df.rename(columns={df.columns[0]: "Date"}, inplace=True)
		
		if "Date" in df.columns:
			df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
		
		# Ensure expected columns
		for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
			if col not in df.columns:
				df[col] = np.nan
		# If OHLC are missing but Adj Close has any values, backfill from Adj Close
		if "Adj Close" in df.columns and df["Adj Close"].notna().any():
			for _c in ["Open", "High", "Low", "Close"]:
				df[_c] = df[_c].fillna(df["Adj Close"]) 
		
		df["Dividends"] = df.get("Dividends", 0.0)
		df["StockSplits"] = df.get("StockSplits", df.get("Stock Splits", 0.0))
		
		# Select and reorder columns
		expected_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "StockSplits"]
		df = df[expected_cols]
		
		# Debug: Show data before cleaning
		st.info(f"Raw data shape: {df.shape}")
		if not df.empty:
			st.info(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
			missing_before = df[["Open", "High", "Low", "Close"]].isna().sum()
			st.info(f"Missing values before cleaning: {missing_before.to_dict()}")
		
		# Clean the data
		df_cleaned = clean_stock_data(df)
		
		# Debug: Show data after cleaning
		st.info(f"Cleaned data shape: {df_cleaned.shape}")
		if not df_cleaned.empty:
			st.info(f"Cleaned date range: {df_cleaned['Date'].min()} to {df_cleaned['Date'].max()}")
		
		# Additional validation
		if df_cleaned.empty:
			st.warning("Data became empty after cleaning")
			# Show why it became empty
			if not df.empty:
				critical = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
				missing_critical = df[critical].isna().any(axis=1).sum()
				st.warning(f"Rows with missing critical prices: {missing_critical} out of {len(df)}")
		elif df_cleaned["Close"].isna().all():
			st.warning("All Close prices are NaN after cleaning")
		
		return df_cleaned
		
	except Exception as e:
		st.error(f"Error fetching data for {ticker}: {str(e)}")
		return pd.DataFrame()


def predict_next_close(model, hist_df: pd.DataFrame) -> float | None:
	# Build features for inference to keep the latest row available
	config = FeatureConfig(moving_average_windows=[20, 50], volatility_window=20, target_shift=-1)
	feats = build_features_inference(hist_df, config)
	if feats.empty:
		return None
	# Align inference features with training features
	if hasattr(model, "feature_names_in_"):
		model_feats = list(model.feature_names_in_)
		# Create any missing columns with 0.0 and drop extras
		for col in model_feats:
			if col not in feats.columns:
				feats[col] = 0.0
		X = feats[model_feats]
	else:
		X = feats[[c for c in feats.columns if c != "Date"]]
	# Use the last row and impute any remaining NaNs conservatively
	last_row = X.iloc[[-1]].copy()
	last_row = last_row.ffill(axis=1).bfill(axis=1).fillna(0.0)
	try:
		pred = float(model.predict(last_row)[0])
		return pred
	except Exception:
		return None


def main():
	st.title("Coca-Cola (KO) Stock Analysis, Forecasting, and Live Predictions")

	hist_df, info_df = load_data()

	st.sidebar.header("Controls")
	test_ratio = st.sidebar.slider("Test Ratio", 0.05, 0.4, 0.2, 0.01)
	n_estimators = st.sidebar.slider("n_estimators", 100, 1000, 300, 50)
	max_depth = st.sidebar.slider("max_depth (0 for None)", 0, 50, 0, 1)

	# Data source for EDA/Training
	data_source = st.sidebar.selectbox("Data source for EDA/Training", ["CSV (provided)", "Yahoo Finance (KO)"])
	if data_source == "Yahoo Finance (KO)":
		period = st.sidebar.selectbox("Yahoo period", ["1y", "2y", "5y", "max"], index=2)
		with st.spinner(f"Fetching KO data for {period}..."):
			hist_df = fetch_full_history_for_training("KO", period=period)
		if hist_df.empty:
			st.error("Failed to fetch Yahoo Finance data. Falling back to CSV data.")
			hist_df, _ = load_data()
		else:
			st.success(f"Fetched {len(hist_df)} records from Yahoo Finance")

	tabs = st.tabs(["EDA", "Train Model", "Live Prediction"])

	with tabs[0]:
		st.subheader("Summary Statistics")
		# Arrow-safe describe: stringify datetime/object columns to avoid pyarrow conversion issues
		desc_df = hist_df.copy()
		for col in desc_df.columns:
			if np.issubdtype(desc_df[col].dtype, np.datetime64):
				desc_df[col] = pd.to_datetime(desc_df[col], errors="coerce").dt.strftime("%Y-%m-%d")
			elif desc_df[col].dtype == object:
				# Avoid Timestamps stored as object
				if pd.api.types.is_datetime64_any_dtype(pd.Series(desc_df[col].dropna().iloc[:1])):
					desc_df[col] = pd.to_datetime(desc_df[col], errors="coerce").dt.strftime("%Y-%m-%d")
				else:
					desc_df[col] = desc_df[col].astype(str)
		# Drop Date column from summary to avoid Arrow conversion issues
		desc_cols = [c for c in desc_df.columns if c != "Date"]
		st.dataframe(desc_df[desc_cols].describe(include="all"))

		st.subheader("Price Over Time with Moving Averages")
		feats_preview = prepare_featured_data(hist_df)
		# Merge MAs back with Date for plotting
		ma_cols = [c for c in feats_preview.columns if c.startswith("MA_")]
		plot_df = hist_df.merge(feats_preview[["Date"] + ma_cols], on="Date", how="left")
		plot_price_with_ma(plot_df)

		st.subheader("Correlation Heatmap (Engineered Features)")
		plot_correlation_heatmap(feats_preview.drop(columns=["Target_Close"]))

	with tabs[1]:
		st.subheader("Train Random Forest")
		rf_cfg = RFConfig(n_estimators=int(n_estimators), max_depth=(None if max_depth == 0 else int(max_depth)))
		
		try:
			feats = prepare_featured_data(hist_df)
			if feats.empty:
				st.error("No data available for training. Check your data source and try again.")
			else:
				st.info(f"Training with {len(feats)} samples")
				model, train_metrics, test_metrics = train_model_pipeline(feats, test_ratio, rf_cfg)

				col1, col2 = st.columns(2)
				with col1:
					st.markdown("**Train Metrics**")
					st.write(train_metrics)
				with col2:
					st.markdown("**Test Metrics**")
					st.write(test_metrics)

				if st.button("Save Model"):
					save_model(model)
					st.success("Model saved to models/random_forest.pkl")
		except Exception as e:
			st.error(f"Training failed: {str(e)}")
			st.info("Try reducing the test ratio or using a different data source.")

	with tabs[2]:
		st.subheader("Live Data Fetch and Next-Day Prediction (KO)")
		live_df = fetch_live_history("KO", lookback_days=500)
		if not live_df.empty and "Date" in live_df.columns:
			st.write(f"Latest live data up to: {pd.to_datetime(live_df['Date']).max().date()}")
		else:
			st.warning("No live data available right now. Try again later.")

		# Try loading a saved model, else train from historical CSV or Yahoo selection
		model = None
		try:
			model = load_model()
			st.info("Loaded saved model.")
		except Exception:
			st.warning("No saved model found. Training a new one from current data source.")
			try:
				rf_cfg = RFConfig(n_estimators=int(n_estimators), max_depth=(None if max_depth == 0 else int(max_depth)))
				feats_src = prepare_featured_data(hist_df)
				if not feats_src.empty:
					X_train, y_train = get_feature_target_arrays(feats_src)
					model = train_random_forest(X_train, y_train, rf_cfg)
				else:
					st.error("Cannot train model: no data available")
			except Exception as e:
				st.error(f"Failed to train model: {str(e)}")

		if model is not None:
			pred_close = predict_next_close(model, live_df) if not live_df.empty else None
			last_close = live_df.iloc[-1]["Close"] if not live_df.empty else None

			col1, col2 = st.columns(2)
			with col1:
				st.metric(label="Last Close (KO)", value=f"{last_close:.2f}" if last_close else "-")
			with col2:
				st.metric(label="Predicted Next Close (KO)", value=f"{pred_close:.2f}" if pred_close else "-")

			st.markdown("Note: Model predicts next-day close using engineered features computed on live data.")
		else:
			st.error("No model available for predictions. Please train and save a model first.")


if __name__ == "__main__":
	main()
