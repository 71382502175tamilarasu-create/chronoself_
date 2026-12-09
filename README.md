# ChronoSelf: A Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction

ChronoSelf learns hourly, daily, and weekly human behavioural patterns using a **Three-Clock Temporal Attention** architecture in PyTorch, paired with uncertainty abstention (`"I am not sure"`), routine drift detection, counterfactual simulation, period-level unlearning, FastAPI, SQLite, and a 12-view React dashboard.

## Quick Start (Backend & Experiments)

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run full verification suite
.\.venv\Scripts\python.exe -m pytest tests/

# 3. Run reproducible benchmark & ablation script
#    (pass --casas, --extrasensory, or --studentlife for real public datasets)
.\.venv\Scripts\python.exe scripts/run_experiments.py --demo-data --epochs 12
.\.venv\Scripts\python.exe scripts/generate_figures.py --input artifacts/experiments/results.json --out-dir artifacts/figures

# 4. Launch FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn chronoself.api.main:app --reload --port 8000
```

## Frontend Dashboard (React + Vite)

> Requires **Node.js 18+** installed and available in `PATH`.

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (requests to `/api/*` proxy automatically to FastAPI on port `8000`).

## Ethics & Limitations
- Uses anonymised/consented public datasets (`CASAS` CC BY 4.0, `ExtraSensory`, `StudentLife` sensing-only) and strictly avoids inferring medical or sensitive traits.
- **What-If Time Machine** and **Why Timeline** outputs reflect learned temporal associations, not proven causal effects.
- **Prediction Influence Meter** requires multi-day real-user studies to evaluate behavioural reactivity; an interactive simulated demo mode is included for demonstration.
