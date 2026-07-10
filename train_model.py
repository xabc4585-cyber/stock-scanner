"""
Trains the swing-trading model on the full stock universe.
Run this periodically (weekly is a sensible cadence via GitHub Actions) -
not every single day, since retraining needs 3 years of history per stock
and doesn't meaningfully change day to day.

Outputs: model.pkl (the trained model), training_log.csv (a record of
each training run's stats, so we can watch performance over time).
"""
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from stock_list import NSE_TOP_200
from features import add_technical_features, TECHNICAL_FEATURES, ALL_FEATURES
from fundamentals import get_fundamentals_bulk

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


def download_price_history(tickers, period="3y"):
    data = {}
    for i, stock in enumerate(tickers):
        try:
            df = yf.download(stock, period=period, interval="1d", progress=False)
            if len(df) > 150:
                data[stock] = df
        except Exception as e:
            print(f"Skipped {stock}: {e}")
        if (i + 1) % 25 == 0:
            print(f"  ...downloaded {i + 1}/{len(tickers)}")
    return data


def build_dataset(price_data, fundamentals_df):
    processed = []
    fund_lookup = fundamentals_df.set_index("Ticker")

    for ticker, df in price_data.items():
        feat = add_technical_features(df, label=True)
        feat["Ticker"] = ticker

        if ticker in fund_lookup.index:
            for col in ["PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity",
                        "Profit_Margin", "Revenue_Growth"]:
                feat[col] = fund_lookup.loc[ticker, col]
        else:
            for col in ["PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity",
                        "Profit_Margin", "Revenue_Growth"]:
                feat[col] = np.nan

        processed.append(feat)

    combined = pd.concat(processed).sort_index()
    return combined


def main():
    print("=== Step 1: Downloading price history ===")
    price_data = download_price_history(NSE_TOP_200)
    print(f"Got price history for {len(price_data)}/{len(NSE_TOP_200)} stocks")

    print("\n=== Step 2: Fetching fundamentals ===")
    fundamentals_df = get_fundamentals_bulk(
        list(price_data.keys()),
        cache_path=f"{DATA_DIR}/fundamentals_cache.csv",
        max_age_days=7
    )

    print("\n=== Step 3: Building feature dataset ===")
    all_data = build_dataset(price_data, fundamentals_df)

    # Only require technical features to be present (fundamentals may legitimately
    # be missing for some stocks - we don't want to throw away all their data)
    all_data = all_data.dropna(subset=TECHNICAL_FEATURES + ["Target"])

    # Fill missing fundamentals with the median across the dataset (a neutral guess)
    for col in ["PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity", "Profit_Margin", "Revenue_Growth"]:
        all_data[col] = all_data[col].fillna(all_data[col].median())

    print(f"Total training samples: {len(all_data)}")
    print(f"Positive ('Target=1') rate: {all_data['Target'].mean() * 100:.1f}%")

    print("\n=== Step 4: Training model ===")
    split_index = int(len(all_data) * 0.85)
    train = all_data.iloc[:split_index]
    test = all_data.iloc[split_index:]

    model = RandomForestClassifier(
        n_estimators=400, max_depth=7, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(train[ALL_FEATURES], train["Target"])

    preds = model.predict(test[ALL_FEATURES])
    report = classification_report(test["Target"], preds, output_dict=True, zero_division=0)

    print("\n=== Held-out test performance ===")
    print(classification_report(test["Target"], preds, zero_division=0))

    # Save model
    joblib.dump(model, f"{DATA_DIR}/model.pkl")
    print(f"\nModel saved to {DATA_DIR}/model.pkl")

    # Log this training run so we can track model quality over time
    log_entry = pd.DataFrame([{
        "Trained_Date": datetime.now().strftime("%Y-%m-%d"),
        "Num_Stocks": len(price_data),
        "Num_Samples": len(all_data),
        "Positive_Rate": round(all_data["Target"].mean(), 4),
        "Test_Precision_Class1": round(report["1"]["precision"], 4),
        "Test_Recall_Class1": round(report["1"]["recall"], 4),
    }])

    log_path = f"{DATA_DIR}/training_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        log_entry = pd.concat([existing, log_entry], ignore_index=True)
    log_entry.to_csv(log_path, index=False)
    print("Training log updated.")


if __name__ == "__main__":
    main()
