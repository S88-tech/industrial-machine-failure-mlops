import pandas as pd
RAW_FEATURES = ["temperature_c","vibration_mm_s","pressure_bar","operating_hours_since_service","workload_pct","days_since_maintenance"]
MODEL_FEATURES = RAW_FEATURES + ["thermal_load","maintenance_stress","pressure_deviation"]

def build_features(frame):
    x = frame.copy()
    x["thermal_load"] = x.temperature_c * x.workload_pct / 100
    x["maintenance_stress"] = x.operating_hours_since_service * x.vibration_mm_s
    x["pressure_deviation"] = (x.pressure_bar - 7.0).abs()
    return x[MODEL_FEATURES]

def save_features():
    from src.config import RAW, PROCESSED
    for filename, output in [("machines_v1.csv","features_v1.csv"),("machines_v2.csv","features_v2.csv"),("heldout.csv","heldout_features.csv")]:
        df = pd.read_csv(RAW/filename)
        out = build_features(df)
        out["record_id"], out["condition"], out["failure_risk"] = df.record_id, df.condition, df.failure_risk
        out.to_csv(PROCESSED/output, index=False)
