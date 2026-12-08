# Quality gates / regression tests for the SLA model (used by CI)
import json, sys, joblib, pandas as pd
import importlib.util
spec = importlib.util.spec_from_file_location("tp", "train_pipeline.py")
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)

import os
CLEAN = os.path.join(os.environ.get("CW2_DATA_DIR", "data"), "incident_event_log.csv")
tp.CLEAN = CLEAN

def main():
    df = tp.load()
    X, y = tp.features(df)
    # hold out the same split as training
    from sklearn.model_selection import train_test_split
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = joblib.load("models/v2-histgb-fe.joblib")
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
    m = {
        "accuracy": accuracy_score(y_te, pred),
        "recall_breach": recall_score(y_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, prob),
    }
    gates = {"accuracy_min": 0.68, "recall_breach_min": 0.55, "roc_auc_min": 0.72}
    failed = [k for k, v in gates.items() if m[k.replace("_min", "")] < v]
    print(json.dumps({"metrics": {k: round(v, 4) for k, v in m.items()},
                      "gates": gates, "failed": failed}))
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
