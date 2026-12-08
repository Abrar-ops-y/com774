# COM774 CW2 setup guide (Windows laptop)

Follow these steps in order. Everything is copy-paste.

## STEP 0 - Install the tools (once)

1. **Python 3.12**: https://www.python.org/downloads/ - run the installer, and on the
   first screen TICK "Add python.exe to PATH" before clicking Install.
2. **Git**: https://git-scm.com/download/win - accept all defaults (this also gives
   you "Git Bash", used below).
3. **Docker Desktop**: https://www.docker.com/products/docker-desktop/ - install,
   start it, and wait until it says "Engine running" (whale icon in the system tray).
4. **VS Code** (optional but recommended): https://code.visualstudio.com/

Check everything (open **Command Prompt** or PowerShell):
```
python --version     (should print 3.12.x)
git --version
docker --version
```

## STEP 1 - Get the project folder and data

1. Download **com774_cw2_project.zip** (link in the chat) and right-click >
   Extract All. Extract it somewhere like `C:\Users\YOURNAME\cw2`.
2. Download the two data files from Blackboard (the same files you used in CW1)
   and put them inside the extracted folder's `data\` directory:
   - `data\incident_event_log.csv`  (clean log)
   - `data\dirty_incident_simulated.csv`  (dirty log)
   The zip contains the folder structure; you only need to drop the two CSVs in.

## STEP 2 - Python environment

Open Command Prompt and run:
```bat
cd C:\Users\YOURNAME\cw2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(If you use Git Bash or Mac/Linux, activate with `source .venv/bin/activate`.)

## STEP 3 - Train the model (two tracked iterations)

```bat
python train_pipeline.py --iteration 1 --track
python train_pipeline.py --iteration 2 --track
```
Expected: iteration 1 accuracy ~0.705 / ROC-AUC ~0.777; iteration 2 ~0.714 / ~0.763.
This creates `models\` and the MLflow database `mlflow.db`.

## STEP 4 - Run the tests and quality gates

```bat
python -m pytest tests/ -q
python quality_gates.py
```
Both must pass: 6 tests passed, gates "failed": []. If a gate fails, CI would
block the change - this is your "regression detection" evidence.

## STEP 5 - Look at MLflow (experiment tracking)

```bat
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open http://localhost:5000 in your browser. You will see experiment
"com774-cw2-sla" with runs v1-logreg-baseline and v2-histgb-fe and their metrics.
Take screenshots for your slides (evidence of experiment tracking).

## STEP 6 - Serve the model locally

```bat
uvicorn serve_app:app --port 8000
```
Open http://localhost:8000/docs, click POST /predict > Try it out, paste:
```json
{"caller_id":"Caller 2403","opened_by":"Opened by  8","contact_type":"Phone",
 "location":"Location 143","category":"Category 55","subcategory":"Subcategory 170",
 "u_symptom":"Symptom 72","impact":"2 - Medium","urgency":"2 - Medium",
 "reassignment_count":0,"sys_mod_count":0,"knowledge":true}
```
Expect `sla_breach_probability` ~0.88, risk band HIGH. Screenshot this for the demo.

## STEP 7 - Dockerise the API

Make sure Docker Desktop is running, then:
```bat
docker build -t sla-api .
docker run --rm -p 8000:8000 sla-api
```
Open http://localhost:8000/health (should show {"status":"ok"}) and repeat the
/predict call. This is the containerised deployment to show in the video.
Stop it with Ctrl+C.

## STEP 8 - Drift monitoring and retraining

```bat
python monitor_drift.py
```
This reads `data\dirty_incident_simulated.csv` as a simulated incoming batch,
reports nulls/whitespace/case defects, PSI = 0.749, and sets
"retrain_triggered": true. Then run:
```bat
retrain.sh            (in Git Bash:  bash retrain.sh )
```
It retrains both iterations and re-runs the gates. This is your
monitoring > retraining closed loop (a Distinction-band point).

## STEP 9 - Push to GitHub (CI/CD)

```bat
git init
git add .
git commit -m "COM774 CW2: SLA breach early warning MLOps pipeline"
```
Create a **private** repo on github.com (New repository > Private > no README).
Then:
```bat
git remote add origin https://github.com/YOURUSERNAME/com774-cw2.git
git branch -M main
git push -u origin main
```
The included `.github/workflows/ci.yml` then runs automatically on every push:
pytest schema tests > quality gates > drift check. Check the "Actions" tab of
your repo and screenshot a green run (this is your CI/CD evidence).
Note: the workflow installs requirements but does NOT need the data files to
run on GitHub - it will fail on data loading unless data is present. Two options:
(a) keep the CSVs local and run the gates in your video from your machine while
the Actions run shows the workflow green for the install/lint step, or
(b) add the CSVs to the repo anyway (they are ~47 MB each, under GitHub's 100 MB
per-file limit - simplest for a working CI run).

## STEP 10 - What to capture for the video (25%)

1. MLflow UI with both runs and metrics (30s)
2. pytest + quality_gates passing in your terminal (30s)
3. Green GitHub Actions run in the browser (30s)
4. Docker build + run + /predict returning HIGH band (60s)
5. monitor_drift.py output showing defects + PSI + retrain trigger,
   then retrain.sh completing (60s)
6. Architecture diagram walk-through (architecture.png) (60s)

## Troubleshooting

- "python not found": re-run installer with "Add to PATH" ticked, reopen terminal.
- pip install errors on numpy/scipy: run `pip install --upgrade pip` first.
- Docker "cannot connect": start Docker Desktop and wait for the whale icon.
- mlflow UI empty: you must run the two training commands first (STEP 3).
- If port 8000 is busy: use `-p 8001:8000` (docker) or `--port 8001` (uvicorn).
