# VoltFleet — Nagpur EV Fleet Simulator, MaskablePPO Agent & AI Server

> **Simulated Data Notice**: All vehicle parameters, charger locations/plugs, delivery demand, electricity tariffs, and traffic profiles in this prototype are **simulated assumptions** calibrated to typical Indian light commercial EVs. They are not real-world measurements. See [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).

## Architecture (AI & Simulation Service)

This repository implements the **Python AI & Simulation** service for VoltFleet (Technex-26 PS ID: R2):
- **Discrete-event simulator (`voltfleet/sim/`)**: Pure Python + NumPy event heap modeling EV energy consumption (distance, payload, time-of-day traffic, zone incidents), 1-minute stepped CC-CV charging with taper above 80% SoC, FIFO charger queues, ToU tariffs, battery stress proxy, live disruptions (`inject_event()`), and a hard safety layer that prevents stranding.
- **Gymnasium RL Environment (`voltfleet/env/fleet_env.py`)**: Van-centric event-driven environment with `action_masks()` for `sb3-contrib` `MaskablePPO`, normalized observations, and shaped rewards.
- **Baselines (`voltfleet/planners/`)**: `nearest`, `heuristic` (EDF + energy + off-peak/queue-aware), `random_valid`, and `ppo` (`MaskablePPO` + `VecNormalize`).
- **FastAPI AI & Simulation Server (`voltfleet/api/main.py`)**: CORS-enabled REST + WebSocket API for your external backend/frontend.

## Quickstart

### 1. Install
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
# Optional for online OpenStreetMap download:
# pip install -e ".[osm]"
```

### 2. Build Nagpur Map & Travel Matrices
```powershell
python scripts/build_nagpur_data.py
# Or force offline haversine fallback:
python scripts/build_nagpur_data.py --offline
```

### 3. Generate Scenarios & Benchmark Baselines
```powershell
python scripts/generate_scenarios.py --num-seeds 50 --start-seed 10000
```

### 4. Train MaskablePPO Agent
```powershell
# 50k-step smoke test (~1 min):
python scripts/train.py --quick

# 4-stage curriculum (200k steps, ~3-4 min on CPU):
python scripts/train.py --stages configs/train_demo.yaml --run-dir runs/ppo_curriculum

# Full 4.5M-step curriculum:
python scripts/train.py --stages configs/train_stages.yaml
```

### 5. Evaluate on 200 Held-Out Test Seeds
```powershell
python scripts/evaluate.py --model runs/ppo_curriculum/best_model.zip --vecnorm runs/ppo_curriculum/best_vecnormalize.pkl --out-dir runs/ppo_curriculum
```

### 6. Run the FastAPI AI & Simulation Server
```powershell
uvicorn voltfleet.api.main:app --reload --port 8000
```
API docs (Swagger): `http://localhost:8000/docs`

### 7. Run Tests
```powershell
pytest -q
```

## Key API Endpoints
- `GET /health` — Server status, loaded PPO model path, `geo_mode`, `simulated_data: true`
- `GET /places` — Nagpur hubs, chargers, and sampled customer nodes
- `POST /scenario` — Generate and store a seeded scenario
- `POST /runs` — Run a full episode (`ppo`, `nearest`, `heuristic`, `random`) and return KPIs + event log
- `GET /runs/{id}`, `GET /runs/{id}/events`, `GET /runs/{id}/timeseries`
- `POST /compare` — Run all policies on the same scenario side-by-side
- `GET /route?from=&to=` — Cached display polyline between key nodes
- `GET /driver/{run_id}/{van_id}/state?t=` — Van state and next action at minute `t`
- `POST /sessions`, `POST /sessions/{id}/advance`, `POST /sessions/{id}/disrupt`, `WS /ws/sessions/{id}` — Live stepping & disruption injection

## Limitations
- Uses simulated demand, traffic multipliers, and placeholder charger locations (`geo_mode="fallback"` when OSMnx is not installed).
- Battery stress score is a simple heuristic proxy, not an electrochemical degradation model.
- Single-city scope (Nagpur, 3–15 vans, 1 simulated 16-hour day).
