# ChronoSelf: A Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction

ChronoSelf learns hourly, daily, and weekly human behavioural patterns using a **Three-Clock Temporal Attention** architecture in PyTorch, paired with uncertainty abstention (`"I am not sure"`), routine drift detection, counterfactual simulation, period-level unlearning, an embedded AI doubt-clearing collaborator, FastAPI, SQLite, and React.

## Quick Start (Fresh Clone / Multi-User)

> **Important:** ChronoSelf's UI communicates directly with the local Python/PyTorch FastAPI backend (`/api/*`). Always open the app through the running FastAPI server (`http://127.0.0.1:8000/app/` or `http://<host-ip>:8000/app/`), not by double-clicking `index.html` or hosting static files without the backend.

### Windows One-Command Launch (Auto-creates `.venv` if missing)

```powershell
.\run_project.ps1
```

### Manual Setup (Any OS)

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .

# 2. (Optional) Download public CASAS smart-home datasets (aruba, milan, cairo, tulum)
.\.venv\Scripts\python.exe scripts/download_datasets.py --datasets aruba milan

# 3. Run full test suite (install dev deps with `pip install -e .[dev]`)
.\.venv\Scripts\python.exe -m pytest tests/

# 4. Run reproducible benchmark & ablation script
.\.venv\Scripts\python.exe scripts/run_experiments.py --demo-data --epochs 12
.\.venv\Scripts\python.exe scripts/generate_figures.py --input artifacts/experiments/results.json --out-dir artifacts/figures

# 5. Launch FastAPI backend + Prebuilt React Dashboard (LAN-accessible via --host 0.0.0.0)
.\.venv\Scripts\python.exe -m uvicorn chronoself.api.main:app --app-dir src --host 0.0.0.0 --port 8000
```

Open **http://127.0.0.1:8000/app/** locally (or `http://<your-lan-ip>:8000/app/` for other devices on the same network). Note that a fresh clone starts with an empty SQLite database; sign in as `demo_user` (or any profile ID), ingest downloaded CASAS files or log activities in **Dataset & Activity Lab**, and click **Train Three-Clock Model**.

## Frontend Development (Optional — prebuilt `frontend/dist/` is included)

```powershell
cd frontend
npm install
npm run build   # or `npm run dev` on port 5173 (proxies /api -> 127.0.0.1:8000)
```

## Ethics & Limitations
- Uses anonymised/consented public datasets (`CASAS` CC BY 4.0, `ExtraSensory`, `StudentLife` sensing-only) and strictly avoids inferring medical or sensitive traits.
- **What-If Time Machine** and **Why Timeline** outputs reflect learned temporal associations, not proven causal effects.
- **Prediction Influence Meter** requires multi-day real-user studies to evaluate behavioural reactivity; an interactive simulated demo mode is included for demonstration.
