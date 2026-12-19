# VoltFleet — Web Frontend & Backend Integration Spec & Prompt

Paste the prompt below directly to your **Web Frontend & Backend developers** so they can build the real-time, game-like dispatcher dashboard and driver app on top of this **Python AI & Simulation Server** (`http://localhost:8000`).

---

## What Is Already Built in This Python AI & Simulation Server

1. **Centralized MaskablePPO Brain (`runs/ppo_v5/best_model.zip`)**
   - One central AI policy observes a **409-dimensional fleet-wide state** (all 15 vehicle slots with live position, remaining km, SoC, payload, predicted free time/SoC; road closures & traffic incidents; top-8 urgent + nearest jobs; top-4 chargers; global workload).
   - Evaluates **33 coordinated actions** (direct delivery, quick charge 55%, full charge 85%, chained `charge_then_deliver`, defer/wait, and `split_divisible` package splitting).
   - Protected by a **deterministic safety layer** (`0` strandings across 200+ held-out test scenarios) and **0.92 charging efficiency**.
2. **Segmented Rolling Discrete-Event Simulator (`voltfleet/sim/engine.py`)**
   - Updates vehicle GPS `(lat, lon)`, remaining km, and battery SoC **segment-by-segment** along routes (`ROUTE_SEGMENT`), not just at start/end.
   - Jobs arrive **dynamically over the operating day (`06:00 AM` to `10:00 PM`)** via `JOB_RELEASE` events (not all at `t = 0`), plus live `POST /sessions/{id}/add_job` mid-game injections.
3. **Human-Readable Plan Preview + Approval Lifecycle (`/plans/*`)**
   - `DRAFT → SIMULATING → READY_FOR_REVIEW → APPROVED / MODIFIED / REJECTED → DISPATCHED`
   - Includes plain-English `plan_summary_text`, per-vehicle `summary_text`, clock timestamps (`06:45 AM`), predicted post-job energy/SoC, and calculation-backed `explanations`.
4. **Human-in-the-Loop Learning (`/ai/learn-from-feedback`)**
   - When the fleet owner modifies an assignment (`POST /plans/{id}/modify` or `POST /sessions/{id}/override`), the system records `(obs, mask, chosen_action)` and fine-tunes the central PPO policy via `POST /ai/learn-from-feedback`.

---

## Copy-Paste Prompt for Your Web / Backend Team

> **Role**: Build the **Node/Backend + React/Next.js Frontend** for **VoltFleet** (Nagpur EV Fleet Command Center + Driver PWA). Do NOT rewrite any simulation, routing, or RL logic — call our **Python AI & Simulation FastAPI Server** at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`). Note: all vehicle, charger, and tariff data are **simulated assumptions** — display a visible `SIMULATED DATA` badge.
>
> ### 1. Make It Feel Like a Real-Time Game / Live Control Room (NOT Static Input/Output)
> - **Live Simulation Game Loop**:
>   1. Call `POST /sessions` (`{ "seed": 20001, "num_vans": 8, "num_jobs": 30, "policy": "ppo" }`) → returns `session_id`.
>   2. Provide **Play / Pause** and **Speed (`1×`, `10×`, `60×`)** controls. While playing, run an interval timer calling `POST /sessions/{id}/tick?dt_min=2.0` (or send `{"dt_min": 2.0}` over `WS /ws/sessions/{id}`) and then `GET /sessions/{id}/state`.
>   3. Smoothly interpolate vehicle markers on the Leaflet/Mapbox map between their previous and current `(lat, lon)`, showing:
>      - Live clock (`clock_str`, e.g., `07:14 AM` → `10:00 PM`)
>      - Vehicle colour by state: **Green** (Available), **Blue** (Delivering), **Amber** (Charging / Queued), **Red** (Broken / Low SoC `< 25%`)
>      - Animated route line (`GET /route?from=&to=`) and live battery % progress bar + payload (`kg`) + predicted arrival & predicted post-job SoC (`predicted_end_soc_pct`).
> - **Dynamic Orders Arriving Over Time**:
>   - `GET /sessions/{id}/state` only returns jobs that have actually arrived (`status != "FUTURE"`). When `new_events` contains `type: "job_release"`, show a live toast/notification (`"New Order J014 arrived — 120kg, due 11:30 AM"`), and animate the customer pin popping onto the map!
>   - Include an **"Add Live Order"** button calling `POST /sessions/{id}/add_job`.
> - **Live Disruptions & Instant Replanning**:
>   - Buttons for **Road Closure**, **Traffic Jam**, **Charger Outage**, **Van Breakdown**, **Battery Drop**, and **Urgent Order** calling `POST /sessions/{id}/disrupt`. Show the AI's replanning event toast immediately.
>
> ### 2. Plain-English Owner Plan Review, Approval & AI Learning
> - Before dispatching a full-day shift, call `POST /plans/propose`:
>   - Display `plan_summary_text` at the top in plain English (no raw technical jargon!).
>   - For each vehicle card, show `vp.summary_text`, `start_soc_pct → end_soc_pct`, `assigned_jobs` (with `release_clock`, `deadline_clock`, `estimated_energy_kwh`), and `charging_stops` (with `start_clock`, `cost_inr`).
>   - Let the owner **reassign a job** (`POST /plans/{id}/modify` with `{"overrides": {"J002": "V02"}}`), see the re-validated/re-simulated impact, then click **Approve** (`POST /plans/{id}/approve`) and **Dispatch** (`POST /plans/{id}/dispatch`).
>   - Add a **"Train AI From My Edits"** button that calls `POST /ai/learn-from-feedback` and shows the updated model loss & sample count!
>
> ### 3. Backend Persistence Note (Your Database)
> - The Python server stores temporary scenarios/runs/plans as JSON files under `runs/api/` and live sessions in memory (30-min TTL).
> - Your backend should persist user accounts, approved fleet plans (`plan_id`, `vehicle_instructions`, `status`), driver check-ins, and company KPI history in your own PostgreSQL/MongoDB database, forwarding simulation & AI requests to the Python server.
