#!/bin/bash
# Retrain trigger script: retrain both iterations and log to MLflow
# (In production this would be called by the monitoring pipeline when drift is detected)
set -e
cd "$(dirname "$0")"
echo "Retrain triggered - running both pipeline iterations"
python3 train_pipeline.py --iteration 1 --track
python3 train_pipeline.py --iteration 2 --track
python3 quality_gates.py
echo "Retrain complete - quality gates passed"
