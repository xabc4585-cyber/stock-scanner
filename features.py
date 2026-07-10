"""
Shared feature engineering logic.
Both the training script and the daily scanner import from here,
so the model is always trained and scored on identically-calculated features.
"""
import numpy as np
import pandas as pd


def calculate_rsi(close_prices, length=14):
    delta = close_prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=length).mean()
    avg_loss = loss.rolling(window=length).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_technical_features(df, hold_days=5, target_return=0.03, label=True):
    """
    Adds all technical indicator features.
    If label=True, also adds the Target column (only possible for historical data
    where we know what happened afterwards - not used for live/latest-day scoring).
    """
    df = df.copy()
    df.columns = df.columns.get_level_values(0)

    df["RSI"] = calculate_rsi(df["Close"], length=14)

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["Price_vs_SMA20"] = (df["Close"] - df["SMA_20"]) / df["SMA_20"]
    df["Price_vs_SMA50"] = (df["Close"] - df["SMA_50"]) / df["SMA_50"]

    df["High_52w"] = df["Close"].rolling(252, min_periods=100).max()
    df["Dist_from_52w_high"] = (df["Close"] - df["High_52w"]) / df["High_52w"]

    sma_20_std = df["Close"].rolling(20).std()
    df["BB_upper"] = df["SMA_20"] + (2 * sma_20_std)
    df["BB_lower"] = df["SMA_20"] - (2 * sma_20_std)
    df["BB_position"] = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    df["Volume_avg_20"] = df["Volume"].rolling(20).mean()
    df["Volume_avg_50"] = df["Volume"].rolling(50).mean()
    df["Volume_spike"] = df["Volume"] / df["Volume_avg_20"]
    df["Volume_trend"] = df["Volume_avg_20"] / df["Volume_avg_50"]

    df["Price_change"] = df["Close"].diff()
    df["Up_volume"] = np.where(df["Price_change"] > 0, df["Volume"], 0)
    df["Down_volume"] = np.where(df["Price_change"] < 0, df["Volume"], 0)
    df["Volume_balance"] = (
        df["Up_volume"].rolling(10).sum() /
        (df["Up_volume"].rolling(10).sum() + df["Down_volume"].rolling(10).sum() + 1)
    )

    if label:
        df["Future_Max"] = df["Close"].shift(-1).rolling(hold_days).max().shift(-(hold_days - 1))
        df["Future_Return"] = (df["Future_Max"] - df["Close"]) / df["Close"]
        df["Target"] = (df["Future_Return"] >= target_return).astype(int)

    return df


TECHNICAL_FEATURES = [
    "RSI", "MACD", "MACD_hist",
    "Price_vs_SMA20", "Price_vs_SMA50", "Dist_from_52w_high",
    "BB_position", "Volume_spike", "Volume_trend", "Volume_balance"
]

# Fundamental features are added separately (features_fundamental.py) since they
# require a different, slower API call (one per stock, not bulk price history).
FUNDAMENTAL_FEATURES = [
    "PE_ratio", "PB_ratio", "ROE", "Debt_to_Equity", "Profit_Margin", "Revenue_Growth"
]

ALL_FEATURES = TECHNICAL_FEATURES + FUNDAMENTAL_FEATURES
