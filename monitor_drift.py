# Drift monitoring: compare incoming (simulated dirty) batch vs training reference
import json, os
import pandas as pd, numpy as np
import joblib, importlib.util

DIRTY = os.path.join(os.environ.get("CW2_DATA_DIR", "data"), "dirty_incident_simulated.csv")
spec = importlib.util.spec_from_file_location("tp", "train_pipeline.py")
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)

REF = {"contact_type": {"Phone": 0.79, "Email": 0.09, "Self service": 0.07, "IVR": 0.05},
       "reassignment_count_mean": 0.0}

def psi(expected, actual, bins=10):
    e = np.array(expected) + 1e-6; a = np.array(actual) + 1e-6
    e = e / e.sum(); a = a / a.sum()
    return float(np.sum((e - a) * np.log(e / a)))

def main():
    dirty = pd.read_csv(DIRTY, low_memory=False)
    raw_rows = len(dirty)
    df = tp.load(DIRTY)  # same cleaning as training = "ingestion normalisation"
    cleaned_rows = len(df)

    report = {"rows_in": raw_rows, "rows_after_cleaning": cleaned_rows,
              "rows_dropped_pct": round(100*(raw_rows-cleaned_rows)/raw_rows, 2),
              "drift": {}}
    ct = df["contact_type"].value_counts(normalize=True)
    cats = sorted(set(REF["contact_type"]) | set(ct.index))
    report["drift"]["contact_type_psi"] = round(psi([REF["contact_type"].get(c,0) for c in cats],
                                                    [ct.get(c,0) for c in cats]), 4)
    report["drift"]["reassignment_count_mean_ref"] = REF["reassignment_count_mean"]
    report["drift"]["reassignment_count_mean_new"] = round(float(df["reassignment_count"].mean()), 4)

    # data-quality defect counts found in the incoming batch
    raw_state = dirty["incident_state"].astype(str)
    report["quality"] = {
        "null_states": int(dirty["incident_state"].isna().sum()),
        "whitespace_states": int(raw_state.str.match(r"\s+.*\s+$").sum()),
        "case_variants": int(raw_state.str.strip().str.lower().ne(raw_state.str.strip()).sum()),
        "sentinel_-100": int(raw_state.str.strip().eq("-100").sum()),
    }

    # model score drift on the cleaned batch
    pipe = joblib.load("models/v2-histgb-fe.joblib")
    Xn, _ = tp.features(df)
    prob = pipe.predict_proba(Xn)[:, 1]
    report["score"] = {"mean": round(float(prob.mean()), 4), "std": round(float(prob.std()), 4)}

    retrain = (report["drift"]["contact_type_psi"] > 0.25 or
               report["rows_dropped_pct"] > 5 or
               report["quality"]["null_states"] > 1000)
    report["retrain_triggered"] = bool(retrain)
    print(json.dumps(report, indent=2))
    os.makedirs("monitoring", exist_ok=True)
    with open("monitoring/latest_drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    main()
