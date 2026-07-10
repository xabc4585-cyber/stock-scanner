"""
Daily scanner: pulls the latest data for the full stock universe, scores each
stock with the trained model, and saves results to data/scan_results.csv
(which the Streamlit dashboard reads and displays).

Run this every day (via GitHub Actions on a schedule) - it's much faster than
training since it only needs ~1 year of recent history per stock, and reuses
the already-trained model.pkl.
"""
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import os
from datetime import datetime

from stock_list import NSE_TOP_200
from features import add_technical_features, TECHNICAL_FEATURES, ALL_FEATURES
from fundamentals import get_fundamentals_bulk

DATA_DIR = "data"


def scan():
    model_path = f"{DATA_DIR}/model.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "No trained model found. Run train_model.py first (this happens "
            "automatically on the first GitHub Actions run)."
        )
    model = joblib.load(model_path)

    fundamentals_df = get_fundamentals_bulk(
        NSE_TOP_200,
        cache_path=f"{DATA_DIR}/fundamentals_cache.csv",
        max_age_days=7
    )
    fund_lookup = fundamentals_df.set_index("Ticker")

    fund_medians = {
        col: fundamentals_df[col].median()
        for col in ["PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity", "Profit_Margin", "Revenue_Growth"]
    }

    results = []
    for stock in NSE_TOP_200:
        try:
            df = yf.download(stock, period="1y", interval="1d", progress=False)
            if len(df) < 150:
                continue

            feat = add_technical_features(df, label=False)
            latest = feat.iloc[-1:][TECHNICAL_FEATURES].copy()

            if latest.isnull().values.any():
                continue

            for col in ["PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity", "Profit_Margin", "Revenue_Growth"]:
                if stock in fund_lookup.index and pd.notna(fund_lookup.loc[stock, col]):
                    latest[col] = fund_lookup.loc[stock, col]
                else:
                    latest[col] = fund_medians[col]

            latest = latest[ALL_FEATURES]
            prob = model.predict_proba(latest)[:, 1][0]

            results.append({
                "Stock": stock,
                "Sector": fund_lookup.loc[stock, "Sector"] if stock in fund_lookup.index else "Unknown",
                "Last_Close": round(df["Close"].iloc[-1].item(), 2),
                "Confidence": round(prob * 100, 1),
                "PE_ratio": fund_lookup.loc[stock, "PE_ratio"] if stock in fund_lookup.index else np.nan,
                "ROE": fund_lookup.loc[stock, "ROE"] if stock in fund_lookup.index else np.nan,
            })
        except Exception as e:
            print(f"Skipped {stock}: {e}")

    results_df = pd.DataFrame(results).sort_values("Confidence", ascending=False)
    results_df["Scan_Date"] = datetime.now().strftime("%Y-%m-%d")

    os.makedirs(DATA_DIR, exist_ok=True)
    results_df.to_csv(f"{DATA_DIR}/scan_results.csv", index=False)

    print(f"Scan complete: {len(results_df)} stocks scored.")
    print(results_df.head(15).to_string(index=False))

    return results_df


if __name__ == "__main__":
    scan()
