"""Per-wishmaster simulated data, Ekart Hazaribagh hub.

Variables kept free (not fixed): hub opening time, each wishmaster's going-out time,
each wishmaster's delivery time per parcel, parcels carried, return time.
Each wishmaster has a fixed skill (wm_id), so speed can be averaged across days.
Experienced share falls with volume: ~70% at 2,000 parcels to ~40% at 5,000 (new ones hired on busy days).
New: max ~20 parcels, ~10 min/parcel. Experienced: 100-180 parcels, ~6 min -> ~4.5 min at 180.
All values SIMULATED - replace with real records to retrain.
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent

def hm(h):  # decimal hours -> HH:MM (24h, wraps past midnight)
    h = h % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"

def run(days=300, seed=11, pool_new=70, pool_exp=80, handover=1.0, load_scale=46.0):
    rng = np.random.default_rng(seed)
    roster = pd.DataFrame({
        "wm_id": [f"WM{i:03d}" for i in range(1, pool_new + pool_exp + 1)],
        "wm_type": ["new"] * pool_new + ["experienced"] * pool_exp})
    roster["base_min"] = np.where(roster.wm_type == "new",
                                  rng.normal(10, 1.2, len(roster)), rng.normal(6, 0.6, len(roster))).clip(3.8, 14)
    rows, daily = [], []
    for d in pd.date_range(end="2026-12-10", periods=days):
        rain = int(rng.random() < (0.35 if d.month in (6, 7, 8, 9) else 0.07))
        fest = int(rng.random() < 0.10)
        parcels = int(np.clip(rng.normal(3200, 650) * (1.25 if fest else 1.0), 2000, 5000))
        n = int(np.clip(round(parcels / load_scale + rng.normal(0, 3)), 40, 100))
        exp_share = float(np.clip(0.70 - (parcels - 2000) / 3000 * 0.30 + rng.normal(0, 0.03), 0.3, 0.8))  # 70% exp at 2000 parcels -> 40% at 5000
        n_exp = int(round(n * exp_share)); n_new = n - n_exp
        day = pd.concat([roster[roster.wm_type == "new"].sample(n_new, random_state=int(rng.integers(1e9))),
                         roster[roster.wm_type == "experienced"].sample(n_exp, random_state=int(rng.integers(1e9)))])
        open_t = rng.choice([8.0, 8.5, 8.75, 9.0, 9.25, 9.5], p=[.1, .2, .2, .25, .15, .1])
        delay = 1.0 + 0.05 * rain + 0.03 * fest + abs(rng.normal(0.03, 0.03))   # no response / OBD
        # parcels: new 8-20, experienced share the rest (cap 180)
        new_load = rng.integers(8, 21, n_new)
        rest = max(parcels - new_load.sum(), n_exp * 100 * 0.4)
        w = rng.gamma(150, 1, n_exp); w /= w.sum()
        exp_load = np.clip(np.round(w * rest), 40, 180).astype(int)
        loads = np.concatenate([new_load, exp_load])
        carried = max(parcels - loads.sum(), 0)
        carried = carried if carried > 30 else 0
        out = np.where(rng.random(n) < 0.35, open_t + rng.uniform(0.5, 1.5, n), 10.0).clip(open_t + .25, 10.0)
        speedup = np.where(day.wm_type.values == "experienced", np.clip(1 - (loads - 100) * 0.0033, 0.72, 1.0), 1.0)
        mpp = (day.base_min.values * speedup * delay * rng.lognormal(0, 0.07, n)).round(2)
        brk = rng.uniform(0.4, 0.9, n)
        field = loads * mpp / 60 + brk
        ret = out + field
        close = ret.max() + handover + rng.normal(0, 0.15)
        for i in range(n):
            rows.append(dict(date=d.date(), wm_id=day.wm_id.values[i], wm_type=day.wm_type.values[i],
                             out_time=hm(out[i]), parcels=int(loads[i]), min_per_parcel=mpp[i],
                             field_hours=round(field[i], 2), return_time=hm(ret[i]),
                             parcels_per_hour=round(loads[i] / field[i], 1)))
        daily.append(dict(date=d.date(), hub_open_time=hm(open_t), rain=rain, festival=fest,
                          total_parcels=parcels, wishmasters=n, new_wm=n_new, experienced_wm=n_exp, experienced_share=round(n_exp / n, 2),
                          last_wm_out_time=hm(out.max()), carried_over_parcels=int(carried),
                          hub_close_time=hm(close), hub_close_hours=round(close, 2)))
    return pd.DataFrame(rows), pd.DataFrame(daily)

if __name__ == "__main__":
    wm, daily = run()
    wm.to_csv(ROOT / "data" / "wm_daily_records.csv", index=False); daily.to_csv(ROOT / "data" / "hub_daily_summary.csv", index=False)
    print(wm.shape, daily.shape)
