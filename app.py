from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hub Closing Predictor | Surya Prakash", page_icon="📦")
st.title("📦 Ekart Hazaribagh: Hub Closing Predictor")
st.caption("pandas + scikit-learn models trained on simulated data. Retrain on real records for real use.")

ROOT = Path(__file__).resolve().parent
M = joblib.load(ROOT / "models" / "hub_models.joblib")
mae = M["metrics"]

def clock(h):
    nxt = h >= 24
    h %= 24
    hh, mm = int(h), int(round((h % 1) * 60))
    if mm == 60: hh, mm = (hh + 1) % 24, 0
    return f"{hh:02d}:{mm:02d}" + (" (next day)" if nxt else "")

def hrs(t):
    return t.hour + t.minute / 60

tab1, tab2 = st.tabs(["1. Hub closing time", "2. Wishmaster return time"])

def v1_predict(parcels, new, exp, open_h, last_out, rain, fest):
    exp_load = (parcels - 14 * new) / max(exp, 1)
    X = pd.DataFrame([{"exp_load": exp_load, "parcels": parcels, "new_wm": new, "exp_wm": exp,
                       "open_h": open_h, "last_out_h": last_out, "rain": rain, "festival": fest}])[M["v1_cols"]]
    return float(M["v1"].predict(X)[0]), exp_load

with tab1:
    c1, c2 = st.columns(2)
    parcels = c1.number_input("Total parcels today", 500, 8000, 3300, 50)
    open_t = c2.time_input("Hub opening time", value=pd.Timestamp("08:45").time())
    new = c1.number_input("New wishmasters", 0, 150, 30)
    exp = c2.number_input("Experienced wishmasters", 1, 150, 38)
    last_out = c1.time_input("Last wishmaster goes out at", value=pd.Timestamp("10:00").time())
    target = c2.time_input("Target closing time", value=pd.Timestamp("21:00").time())
    rain = c1.checkbox("Rain today"); fest = c2.checkbox("Festival / sale day")
    if st.button("Predict closing time", type="primary"):
        h, load = v1_predict(parcels, new, exp, hrs(open_t), hrs(last_out), int(rain), int(fest))
        m = mae["v1_ridge_MAE_min"] / 60
        st.success(f"Expected closing time: **{clock(h)}**")
        st.write(f"Likely window: {clock(h - m)} to {clock(h + m)} (typical error ±{mae['v1_ridge_MAE_min']:.0f} min)")
        st.write(f"Each experienced wishmaster carries about **{load:.0f}** parcels.")
        need = next((e for e in range(1, 301)
                     if v1_predict(parcels, new, e, hrs(open_t), hrs(last_out), int(rain), int(fest))[0] <= hrs(target)), None)
        if need is None:
            st.warning(f"Cannot reach {target:%H:%M} by adding experienced wishmasters.")
        elif need <= exp:
            st.info(f"Already on track for {target:%H:%M}. Minimum experienced needed: {need}.")
        else:
            st.info(f"To close by {target:%H:%M} you need about **{need}** experienced wishmasters (add {need - exp}).")
        if exp > 85 or load > 150:
            st.caption("Outside the range the model learned (experienced up to ~80, up to ~150 parcels each). Treat as rough.")

with tab2:
    c1, c2 = st.columns(2)
    wid = c1.text_input("Wishmaster ID (optional, e.g. WM012)").strip().upper()
    wtype = c2.selectbox("Type", ["experienced", "new"])
    wp = c1.number_input("Parcels given", 1, 250, 80)
    wout = c2.time_input("Going out at", value=pd.Timestamp("10:00").time(), key="wout")
    wr = c1.checkbox("Rain", key="wr"); wf = c2.checkbox("Festival / sale day", key="wf")
    if st.button("Predict return time", type="primary"):
        known = wid in M["skill"]
        if known: wtype = M["wm_types"][wid]
        mpp = M["skill"][wid] if known else M["type_mpp"][wtype]
        X = pd.DataFrame([{"work_h": wp * mpp / 60, "parcels": wp, "is_new": int(wtype == "new"),
                           "rain": int(wr), "festival": int(wf), "out_h": hrs(wout)}])[M["v2_cols"]]
        fh = float(M["v2"].predict(X)[0]); m = mae["v2_ridge_MAE_h"]
        st.success(f"Expected back at: **{clock(hrs(wout) + fh)}**")
        st.write(f"Likely window: {clock(hrs(wout) + fh - m)} to {clock(hrs(wout) + fh + m)} (typical error ±{m * 60:.0f} min)")
        st.write(f"Field time ≈ {fh:.1f} h, speed ≈ {wp / fh:.1f} parcels/hour")
        st.caption((f"{wid} ({wtype}) own speed: " if known else f"No ID match, using {wtype} average: ") + f"{mpp:.1f} min/parcel")
        if wtype == "new" and wp > 22: st.caption("New wishmasters usually do 20 parcels at most.")

with st.expander("Model accuracy (last 20% of days, not used in training)"):
    st.json(mae)
