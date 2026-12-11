# Hub Closing Predictor (Ekart Hazaribagh)

**▶ [Try the live app](https://surya-closing-time-predictor.streamlit.app)**

Python, pandas, scikit-learn, Streamlit. Data is **simulated**; replace `data/*.csv` with real records (same columns) and retrain.

1. **Hub closing time** from parcels, new/experienced wishmasters, opening time, last going-out time, rain, festival. Also shows experienced wishmasters needed for a target time.
2. **Wishmaster return time** from wishmaster ID/type, parcels, going-out time, rain, festival (uses each ID's own speed).

```bash
pip install -r requirements.txt
python src/generate_data.py   # optional: regenerate simulated data
python src/train_models.py    # trains and saves models/hub_models.joblib
streamlit run app.py
```

Data files: `data/wm_daily_records.csv` (one row per wishmaster per day), `data/hub_daily_summary.csv` (one row per day).

## Open in VS Code (anyone)
1. Install [Python](https://www.python.org/downloads/) and [VS Code](https://code.visualstudio.com/).
2. Open this folder: **File > Open Folder** (or run `code .` inside it). Accept the "install recommended extensions" prompt.
3. Press **Ctrl+Shift+B** (runs install, train, then the app), or press **F5** and pick "Run Streamlit app".
4. The app opens in your browser at http://localhost:8501.
