import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import RAW, PROCESSED

def make_rows(n, condition, seed, offset):
    rng = np.random.default_rng(seed)
    stress = condition == "high_workload"
    workload = rng.normal(88 if stress else 58, 6 if stress else 9, n).clip(75 if stress else 35, 100 if stress else 78)
    temp = rng.normal(82 if stress else 66, 6 if stress else 5, n)
    vibration = rng.normal(5.8 if stress else 3.0, 1.1 if stress else .8, n).clip(2 if stress else .5, 10 if stress else 6)
    pressure = rng.normal(7.8 if stress else 7.0, .5 if stress else .35, n).clip(6.2 if stress else 5.8, 9.5 if stress else 8.2)
    hours = rng.normal(510 if stress else 260, 130 if stress else 95, n).clip(100 if stress else 10, 950 if stress else 520)
    days = rng.normal(62 if stress else 28, 22 if stress else 16, n).clip(10 if stress else 1, 150 if stress else 85)
    z = -8 + .045*(temp-60) + .42*(vibration-2) + .75*np.abs(pressure-7) + .0035*hours + .035*(workload-50) + .018*days
    prob = 1/(1+np.exp(-z))
    labels = np.where(rng.random(n) < prob, "High", "Normal")
    return pd.DataFrame({
        "record_id":[f"{condition.upper()}-{offset+i:04d}" for i in range(n)],
        "condition":condition, "temperature_c":temp.round(2),
        "vibration_mm_s":vibration.round(2), "pressure_bar":pressure.round(2),
        "operating_hours_since_service":hours.round(1), "workload_pct":workload.round(1),
        "days_since_maintenance":days.round(1), "failure_risk":labels
    })

def generate_data():
    v1 = make_rows(300, "normal", 41, 1)
    added = make_rows(140, "high_workload", 99, 1)
    v2 = pd.concat([v1, added], ignore_index=True)
    train_parts, test_parts = [], []
    for _, group in v2.groupby("condition"):
        test, train = train_test_split(group, test_size=.8, random_state=2026, stratify=group.failure_risk)
        test_parts.append(test); train_parts.append(train)
    heldout = pd.concat(test_parts).sort_values("record_id").reset_index(drop=True)
    v1.to_csv(RAW/"machines_v1.csv", index=False)
    v2.to_csv(RAW/"machines_v2.csv", index=False)
    heldout.to_csv(RAW/"heldout.csv", index=False)
    manifest = pd.concat([
        pd.concat(train_parts)[["record_id","condition"]].assign(split="train"),
        heldout[["record_id","condition"]].assign(split="heldout")
    ]).sort_values("record_id")
    manifest.to_csv(PROCESSED/"split_manifest.csv", index=False)
    (RAW/"CHANGELOG.txt").write_text(
        "V1: 300 normal-production records.\nV2: retains V1 and adds 140 high-workload records.\n"
        "Stress condition has higher workload, temperature, vibration, operating hours and maintenance age.\n"
        "20% from each condition is reserved as common held-out evaluation data before model fitting.\n",
        encoding="utf-8")
    print(f"V1={len(v1)} rows; V2={len(v2)} rows; shared heldout={len(heldout)} rows")
    return v1, v2, heldout

if __name__ == "__main__":
    generate_data()
