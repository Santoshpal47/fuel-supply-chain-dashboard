# Fuel Supply Chain Dashboard

This is a working prototype of the thesis described in `40.pdf`.

## What it does

- Uploads multiple `.xlsx`, `.xls`, or `.csv` MDP files.
- Normalizes date formats and header aliases.
- Computes stock, ullage, fill %, and days of cover.
- Flags outliers with IQR rules.
- Pulls official PPAC domestic consumption data from Apr 2023 through Apr 2026.
- Fits a SARIMA baseline on the live monthly series.
- Fits a neural residual learner for the hybrid forecast.
- Renders the dashboard, alerts, and comparison charts.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:8000
```

## Notes

- The dashboard starts with the live PPAC benchmark series by default.
- When you upload real files, the server reprocesses the data and updates the views.
- The hybrid forecast uses a neural residual learner. The structure is modular, so a true LSTM backend can be swapped in later if needed.
