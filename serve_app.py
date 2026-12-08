# Serving app: SLA breach early-warning API
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="SLA Breach Early Warning API", version="1.0")
pipe = joblib.load("models/v2-histgb-fe.joblib")

class Incident(BaseModel):
    caller_id: str
    opened_by: str
    contact_type: str
    location: str
    category: str
    subcategory: str
    u_symptom: str
    impact: str
    urgency: str
    reassignment_count: int = 0
    sys_mod_count: int = 0
    knowledge: bool = False

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(inc: Incident):
    import pandas as pd
    row = pd.DataFrame([inc.model_dump()])
    prob = float(pipe.predict_proba(row)[:, 1][0])
    return {
        "sla_breach_probability": round(prob, 4),
        "risk_band": "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW",
        "recommendation": "prioritise triage" if prob >= 0.7 else "standard queue",
    }
