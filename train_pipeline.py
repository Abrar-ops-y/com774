# COM774 CW2 - SLA breach early-warning training pipeline (two tracked iterations)
import os, json, argparse
import pandas as pd
import numpy as np

DATA_DIR = os.environ.get("CW2_DATA_DIR", "data")
CLEAN = os.path.join(DATA_DIR, "incident_event_log.csv")

OPENING_ONLY = ["caller_id", "opened_by", "contact_type", "location",
                "category", "subcategory", "u_symptom", "impact", "urgency",
                "reassignment_count", "sys_mod_count", "knowledge"]

def load_cleaned(path=CLEAN):
    df = pd.read_csv(path, low_memory=False)
    df = df[~df["number"].astype(str).str.startswith("?")]
    df = df[df["number"] != "number"]  # stray header repeats if any
    # clean up whitespace/case issues (dirty-data robustness)
    for c in ["incident_state", "contact_type", "location", "category",
              "subcategory", "u_symptom", "impact", "urgency", "caller_id", "opened_by"]:
        df[c] = df[c].astype(str).str.strip()
    df.loc[df["incident_state"].isin(["-100"]), "incident_state"] = "New"
    df = df.drop_duplicates(subset=["number", "incident_state"])
    return df

def load(path=CLEAN, dedupe_state=None):
    df = load_cleaned(path)
    # one row per incident: the opening record (state New); if a number has no
    # 'New' record, fall back to its first state chronologically
    open_rows = df[df["incident_state"] == "New"].set_index("number")
    missing = df.loc[~df["number"].isin(open_rows.index)]
    if len(missing):
        firsts = (missing.sort_values("sys_created_at")
                  .groupby("number", as_index=False).first().set_index("number"))
        open_rows = pd.concat([open_rows, firsts])
    closed = df[df["incident_state"].isin(["Closed", "Closed Complete"])].set_index("number")
    y = closed["made_sla"].reindex(open_rows.index)
    data = open_rows[OPENING_ONLY].copy()
    data["made_sla"] = y
    data = data.dropna(subset=["made_sla"])
    return data

def features(df):
    X = df[OPENING_ONLY].copy()
    # target: SLA BREACH = 1 (made_sla True means the SLA was met)
    y = 1 - df["made_sla"].astype(int)
    X["u_symptom"] = X["u_symptom"].fillna("?")
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", type=int, default=1)
    ap.add_argument("--track", action="store_true", help="log to local MLflow")
    args = ap.parse_args()

    df = load()
    X, y = features(df)
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"rows={len(df)}  pos_rate={y.mean():.4f}  train={len(X_tr)} test={len(X_te)}")

    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                                 recall_score, f1_score, average_precision_score)

    cat = ["caller_id", "opened_by", "contact_type", "location",
           "category", "subcategory", "u_symptom"]
    num = ["reassignment_count", "sys_mod_count"]
    bin_cols = ["knowledge", "impact", "urgency"]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=200), cat),
        ("num", StandardScaler(), num),
    ], remainder="drop")

    if args.iteration == 1:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        tag = "v1-logreg-baseline"
    else:
        # v2: one-hot for low-card cats, native categorical handling for high-card
        low_card = ["contact_type", "category", "impact", "urgency", "knowledge"]
        hi_card = ["caller_id", "opened_by", "location", "subcategory", "u_symptom"]
        pre2 = ColumnTransformer([
            ("low", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_card),
            ("num", StandardScaler(), num),
        ], remainder="drop")
        # HistGB needs dense; encode high-card cats as integer codes
        X2 = X.copy()
        for c in hi_card:
            codes, uniq = pd.factorize(X2[c])
            X2[c] = codes
        cat_idx = [X2.columns.get_loc(c) for c in hi_card]
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(
            categorical_features=cat_idx, max_iter=300, learning_rate=0.1,
            class_weight="balanced", random_state=42)
        pre = pre2
        X_tr, X_te = X2.loc[X_tr.index], X2.loc[X_te.index]
        tag = "v2-histgb-fe"

    pipe = Pipeline([("prep", pre), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    prob = pipe.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, prob),
        "pr_auc": average_precision_score(y_te, prob),
        "precision_breach": precision_score(y_te, pred, zero_division=0),
        "recall_breach": recall_score(y_te, pred, zero_division=0),
        "f1_breach": f1_score(y_te, pred, zero_division=0),
    }
    # business metrics: SLA breach alerting needs high recall on the minority class
    print(json.dumps({"iteration": args.iteration, "tag": tag, **{k: round(v, 4) for k, v in metrics.items()}}, indent=2))

    if args.track:
        import mlflow, mlflow.sklearn
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("com774-cw2-sla")
        with mlflow.start_run(run_name=tag):
            mlflow.log_params({"iteration": args.iteration, "model": tag, "features": len(X_tr.columns)})
            mlflow.log_metrics(metrics)
            import shutil
            shutil.rmtree(f"models/{tag}", ignore_errors=True)
            mlflow.sklearn.save_model(pipe, f"models/{tag}",
                skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                                     "functools.partial", "sklearn.utils.validation.check_array"])

    import joblib
    joblib.dump(pipe, f"models/{tag}.joblib")
    with open(f"models/{tag}_metrics.json", "w") as f:
        json.dump({"tag": tag, "iteration": args.iteration, **metrics}, f, indent=2)

if __name__ == "__main__":
    main()
