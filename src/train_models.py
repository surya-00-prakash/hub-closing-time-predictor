"""Run from the project folder: python src/train_models.py
Version 1 (hub closing time) and Version 2 (wishmaster return time).
Run generate_wm_level.py first (or put your real files with the same columns here)."""
import json
import joblib
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def hours(s):  # "HH:MM" -> decimal hours
    h, m = s.split(":"); return int(h) + int(m) / 60

daily = pd.read_csv(ROOT / "data" / "hub_daily_summary.csv"); wm = pd.read_csv(ROOT / "data" / "wm_daily_records.csv")
daily["open_h"] = daily.hub_open_time.map(hours); daily["last_out_h"] = daily.last_wm_out_time.map(hours)
wm["out_h"] = wm.out_time.map(hours)
wm = wm.merge(daily[["date", "rain", "festival", "open_h"]], on="date")

# time-ordered split: first 80% of days train, last 20% test
dates = sorted(daily.date.unique()); cut = dates[int(len(dates) * 0.8)]
d_tr, d_te = daily[daily.date < cut], daily[daily.date >= cut]
w_tr, w_te = wm[wm.date < cut].copy(), wm[wm.date >= cut].copy()

# ---------- Version 2: wishmaster return ----------
type_mpp = w_tr.groupby("wm_type").min_per_parcel.mean().to_dict()
skill = w_tr.groupby("wm_id").min_per_parcel.mean().to_dict()          # each wishmaster's own speed
def v2_features(df):
    s = df.apply(lambda r: skill.get(r.wm_id, type_mpp[r.wm_type]), axis=1)
    return pd.DataFrame({"work_h": df.parcels * s / 60, "parcels": df.parcels,
                         "is_new": (df.wm_type == "new").astype(int), "rain": df.rain,
                         "festival": df.festival, "out_h": df.out_h})
X_tr, X_te = v2_features(w_tr), v2_features(w_te)
v2 = Ridge(alpha=1.0).fit(X_tr, w_tr.field_hours)
v2g = GradientBoostingRegressor(random_state=0).fit(X_tr, w_tr.field_hours)
res = {"v2_ridge_MAE_h": mean_absolute_error(w_te.field_hours, v2.predict(X_te)),
       "v2_ridge_R2": r2_score(w_te.field_hours, v2.predict(X_te)),
       "v2_gbr_MAE_h": mean_absolute_error(w_te.field_hours, v2g.predict(X_te)),
       "v2_baseline_MAE_h": mean_absolute_error(w_te.field_hours, np.full(len(w_te), w_tr.field_hours.mean()))}

# ---------- Version 1: hub closing ----------
def v1_features(d):
    exp_load = (d.total_parcels - 14 * d.new_wm) / d.experienced_wm.clip(lower=1)
    return pd.DataFrame({"exp_load": exp_load, "parcels": d.total_parcels, "new_wm": d.new_wm,
                         "exp_wm": d.experienced_wm, "open_h": d.open_h, "last_out_h": d.last_out_h,
                         "rain": d.rain, "festival": d.festival})
A_tr, A_te = v1_features(d_tr), v1_features(d_te)
v1 = Ridge(alpha=1.0).fit(A_tr, d_tr.hub_close_hours)
v1g = GradientBoostingRegressor(random_state=0, n_estimators=200, max_depth=2).fit(A_tr, d_tr.hub_close_hours)
res.update({"v1_ridge_MAE_min": mean_absolute_error(d_te.hub_close_hours, v1.predict(A_te)) * 60,
            "v1_ridge_R2": r2_score(d_te.hub_close_hours, v1.predict(A_te)),
            "v1_gbr_MAE_min": mean_absolute_error(d_te.hub_close_hours, v1g.predict(A_te)) * 60,
            "v1_baseline_MAE_min": mean_absolute_error(d_te.hub_close_hours, np.full(len(d_te), d_tr.hub_close_hours.mean())) * 60})
res = {k: round(float(v), 3) for k, v in res.items()}
print(json.dumps(res, indent=1))

joblib.dump({"v1": v1, "v1_cols": list(A_tr.columns), "v2": v2, "v2_cols": list(X_tr.columns),
             "type_mpp": type_mpp, "skill": skill,
             "wm_types": wm.drop_duplicates("wm_id").set_index("wm_id").wm_type.to_dict(),
             "metrics": res}, ROOT / "models" / "hub_models.joblib")
print("saved models/hub_models.joblib")
