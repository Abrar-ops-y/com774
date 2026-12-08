# COM774 CW2 - SLA breach early warning

MLOps lifecycle project: predicts at opening time whether an IT incident will
breach its SLA, using only opening-state fields (no leakage). Built on the
incident event log cleaned in CW1.

## Pipeline

1. `data/incident_event_log.csv` (versioned data asset, from CW1)
2. `train_pipeline.py --iteration 1` : LogisticRegression baseline (tracked in MLflow)
3. `train_pipeline.py --iteration 2` : HistGradientBoosting with native categorical
   handling for high-cardinality fields (tracked in MLflow)
4. `quality_gates.py` : regression gates (accuracy, ROC-AUC, recall thresholds)
5. `.github/workflows/ci.yml` : GitHub Actions - schema tests, gates, drift check
6. `serve_app.py` + `Dockerfile` : FastAPI serving in Docker, port 8000
7. `monitor_drift.py` : PSI + data-quality counts on incoming batch (the CW1 dirty
   file simulates production), triggers retraining
8. `retrain.sh` : retrain both iterations and re-run gates

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the two CSVs in data/
python train_pipeline.py --iteration 1 --track
python train_pipeline.py --iteration 2 --track
python quality_gates.py
pytest tests/ -q
python monitor_drift.py
uvicorn serve_app:app --port 8000
```

Full setup walkthrough: see `SETUP_GUIDE.md`.
