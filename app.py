import streamlit as st
import pandas as pd
import os
from datetime import datetime

DATA_DIR = "data"
SCAN_PATH = f"{DATA_DIR}/scan_results.csv"
LOG_PATH = f"{DATA_DIR}/trade_log.csv"
TRAIN_LOG_PATH = f"{DATA_DIR}/training_log.csv"

st.set_page_config(page_title="Swing Trade Scanner", layout="wide")
st.title("📈 NSE Swing Trade Scanner")
st.caption("Educational tool - not financial advice. Always do your own research before trading.")

tab1, tab2, tab3 = st.tabs(["Today's Scan", "Trade Log & Performance", "Model Health"])

# ============================================================
# TAB 1: Today's scan results
# ============================================================
with tab1:
    if not os.path.exists(SCAN_PATH):
        st.warning("No scan results yet. The first automated scan will appear here after the daily job runs.")
    else:
        scan_df = pd.read_csv(SCAN_PATH)
        scan_date = scan_df["Scan_Date"].iloc[0] if "Scan_Date" in scan_df.columns else "unknown"
        st.subheader(f"Results from: {scan_date}")

        col1, col2, col3 = st.columns(3)
        with col1:
            threshold = st.slider("Minimum confidence %", 40, 90, 60)
        with col2:
            sectors = ["All"] + sorted(scan_df["Sector"].dropna().unique().tolist())
            sector_filter = st.selectbox("Filter by sector", sectors)
        with col3:
            max_pe = st.slider("Max P/E ratio (fundamental filter)", 0, 200, 100)

        filtered = scan_df[scan_df["Confidence"] >= threshold]
        if sector_filter != "All":
            filtered = filtered[filtered["Sector"] == sector_filter]
        filtered = filtered[(filtered["PE_ratio"].isna()) | (filtered["PE_ratio"] <= max_pe)]

        st.dataframe(filtered, use_container_width=True, hide_index=True)

        # Sector breakdown - so concentration risk is visible at a glance
        st.subheader("Sector concentration in today's top candidates")
        top_candidates = scan_df[scan_df["Confidence"] >= threshold]
        if len(top_candidates) > 0:
            sector_counts = top_candidates["Sector"].value_counts()
            st.bar_chart(sector_counts)
        else:
            st.info("No candidates at this confidence threshold today.")

# ============================================================
# TAB 2: Trade log + performance tracking
# ============================================================
with tab2:
    st.subheader("Log a new paper trade")

    if not os.path.exists(LOG_PATH):
        os.makedirs(DATA_DIR, exist_ok=True)
        pd.DataFrame(columns=[
            "Entry_Date", "Stock", "Entry_Price", "Confidence",
            "Target_Price", "Stop_Loss_Price", "Exit_Date",
            "Exit_Price", "Actual_Return_Pct", "Outcome", "Notes"
        ]).to_csv(LOG_PATH, index=False)

    log_df = pd.read_csv(LOG_PATH)

    with st.form("new_trade_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            stock = st.text_input("Stock ticker (e.g. INFY.NS)")
            entry_price = st.number_input("Entry price", min_value=0.0, step=0.05)
        with c2:
            confidence = st.number_input("Model confidence %", min_value=0.0, max_value=100.0, step=0.1)
            target_pct = st.number_input("Target % gain", value=3.0, step=0.5)
        with c3:
            stop_pct = st.number_input("Stop-loss % (negative)", value=-2.0, step=0.5)
            notes = st.text_input("Notes (optional)")

        submitted = st.form_submit_button("Log this trade")
        if submitted and stock and entry_price > 0:
            new_row = {
                "Entry_Date": datetime.now().strftime("%Y-%m-%d"),
                "Stock": stock.upper(),
                "Entry_Price": entry_price,
                "Confidence": confidence,
                "Target_Price": round(entry_price * (1 + target_pct / 100), 2),
                "Stop_Loss_Price": round(entry_price * (1 + stop_pct / 100), 2),
                "Exit_Date": "", "Exit_Price": "", "Actual_Return_Pct": "",
                "Outcome": "OPEN", "Notes": notes
            }
            log_df = pd.concat([log_df, pd.DataFrame([new_row])], ignore_index=True)
            log_df.to_csv(LOG_PATH, index=False)
            st.success(f"Logged {stock.upper()} @ {entry_price}")
            st.rerun()

    st.divider()
    st.subheader("Update an open trade's outcome")

    open_trades = log_df[log_df["Outcome"] == "OPEN"]
    if len(open_trades) == 0:
        st.info("No open trades to update.")
    else:
        trade_options = [f"{row.Stock} (entered {row.Entry_Date})" for row in open_trades.itertuples()]
        selected = st.selectbox("Select trade to close", trade_options)
        exit_price = st.number_input("Actual exit price", min_value=0.0, step=0.05, key="exit_price")

        if st.button("Update outcome"):
            idx = open_trades.index[trade_options.index(selected)]
            entry_price = log_df.loc[idx, "Entry_Price"]
            actual_return = round((exit_price - entry_price) / entry_price * 100, 2)
            target_price = log_df.loc[idx, "Target_Price"]
            stop_price = log_df.loc[idx, "Stop_Loss_Price"]

            if exit_price >= target_price:
                outcome = "WIN (Target Hit)"
            elif exit_price <= stop_price:
                outcome = "LOSS (Stop Hit)"
            elif actual_return > 0:
                outcome = "SMALL WIN (Time Exit)"
            else:
                outcome = "SMALL LOSS (Time Exit)"

            log_df.loc[idx, "Exit_Date"] = datetime.now().strftime("%Y-%m-%d")
            log_df.loc[idx, "Exit_Price"] = exit_price
            log_df.loc[idx, "Actual_Return_Pct"] = actual_return
            log_df.loc[idx, "Outcome"] = outcome
            log_df.to_csv(LOG_PATH, index=False)
            st.success(f"Updated: {outcome} ({actual_return}%)")
            st.rerun()

    st.divider()
    st.subheader("Performance summary")
    closed = log_df[log_df["Outcome"] != "OPEN"].copy()
    if len(closed) > 0:
        closed["Actual_Return_Pct"] = pd.to_numeric(closed["Actual_Return_Pct"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Trades closed", len(closed))
        c2.metric("Win rate", f"{(closed['Actual_Return_Pct'] > 0).mean() * 100:.1f}%")
        c3.metric("Avg return/trade", f"{closed['Actual_Return_Pct'].mean():.2f}%")
        st.dataframe(closed, use_container_width=True, hide_index=True)
    else:
        st.info("No closed trades yet - performance stats will appear here once you close some trades.")

# ============================================================
# TAB 3: Model health over time
# ============================================================
with tab3:
    st.subheader("Model training history")
    if os.path.exists(TRAIN_LOG_PATH):
        train_log = pd.read_csv(TRAIN_LOG_PATH)
        st.dataframe(train_log, use_container_width=True, hide_index=True)
        if len(train_log) > 1:
            st.line_chart(train_log.set_index("Trained_Date")[["Test_Precision_Class1", "Test_Recall_Class1"]])
    else:
        st.info("No training history yet.")

    st.caption(
        "Precision (class 1) = when the model says 'buy', how often was it actually right, "
        "on data it hadn't seen. Watch this over time - if it drops significantly, the "
        "model's edge may be weakening and needs attention."
    )
