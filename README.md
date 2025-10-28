
# Coca-Cola Stock Analysis, Prediction, and Live Dashboard

This project analyzes Coca-Cola (KO) historical stock data, engineers features, trains a Random Forest model to predict the next-day Close price, and provides a Streamlit dashboard with EDA, training, and live predictions using yfinance.

## Data
Place the provided CSV files in the project root (already present):
- `Coca-Cola_stock_history.csv`
- `Coca-Cola_stock_info.csv`

Required columns in history: `Date, Open, High, Low, Close, Volume, Dividends, StockSplits` (and optional `Adj Close`).

## Quickstart (Windows PowerShell)

1) Create and activate a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies:
```powershell
pip install -r requirements.txt
```

3) Run the Streamlit app:
```powershell
streamlit run app.py
```

The app opens in your browser. Use the tabs for EDA, Model Training, and Live Prediction.

## What the App Does
- EDA: Summary statistics, Close price line plot with 20/50-day moving averages, correlation heatmap of engineered features.
- Features: 20/50-day moving averages, daily returns, 20-day rolling volatility, and price/volume percent changes.
- Model: Time-based split; RandomForestRegressor baseline; metrics (MAE, RMSE, R²); optional save to `models/random_forest.pkl`.
- Live: Fetches recent KO data via yfinance and predicts the next-day Close using the latest engineered features.

## Notes
- Internet is required for live data via yfinance.
- If no saved model exists, the app trains one from the provided CSV automatically on the Live tab.
- All feature engineering is done in `src/features.py`; data cleaning/splitting in `src/data_utils.py`; model code in `src/model.py`.

## Troubleshooting
- If `streamlit` is not found, ensure the virtual environment is activated.
- If CSV schema mismatch occurs, verify column names match required fields and that `Date` is parsable.
- Corporate network firewalls may block yfinance; if so, use the Train tab with local CSV only.
