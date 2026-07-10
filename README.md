# NSE Swing Trade Scanner

An automated technical + fundamental screening tool for swing trading on the NSE
(top ~200 liquid stocks), with a daily dashboard, paper-trade logging, and periodic
model retraining.

**This is an educational screening tool, not financial advice.** No model
guarantees profit - always apply your own judgment before trading.

## What runs automatically
- **Daily scan** (weekday mornings): scores all ~200 stocks, saves results
- **Weekly retrain** (Sunday nights): retrains the model on the latest 3 years of data

## One-time setup (see the full step-by-step guide in chat)
1. Create a new GitHub repository and upload all these files
2. Go to the repo's "Actions" tab and enable workflows
3. Manually trigger "Weekly Model Retrain" once (Actions tab → select it → "Run workflow")
   - this creates the first model.pkl, since none exists yet
4. Manually trigger "Daily Stock Scan" once to generate the first results
5. Go to share.streamlit.io → "New app" → point it at this repo's `app.py`
6. Your dashboard is now live at a permanent URL you can bookmark

After this, everything runs by itself - just open your Streamlit URL each day.

## Files
- `stock_list.py` - the ~200 stocks scanned (editable anytime)
- `features.py` - technical indicator calculations (shared by training + scanning)
- `fundamentals.py` - fetches P/E, ROE, debt ratios etc. (cached weekly)
- `train_model.py` - retrains the model on 3 years of history
- `scan.py` - daily scoring script
- `app.py` - the Streamlit dashboard
- `data/` - auto-generated: model.pkl, scan_results.csv, trade_log.csv, training_log.csv
