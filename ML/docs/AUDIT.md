# VoltFleet v2 — Technical Codebase Audit (`docs/AUDIT.md`)

> Every finding, line number, constant, and measurement in this document was verified directly against the current repository (`d:\Technex\voltfleet\ML`).

---

## 1. Defect Verification (14 Items)

### 1.1 Late-delivery reward is positive
- **Status**: **Confirmed**
- **Evidence**:
  - `configs/nagpur.yaml` lines 101–106: `on_time_delivery: 25.0`, `late_delivery_base: 8.0`, `late_per_minute: 0.05`, `late_floor: -4.0`, `failed_job_penalty: -35.0`.
  - `voltfleet/env/fleet_env.py` lines 501–502: `deliv += max(rw.late_floor, rw.late_delivery_base - rw.late_per_minute * lateness)`.
  - `voltfleet/sim/config.py` lines 101–106: fallback dataclass defaults diverge (`on_time_delivery: 10.0`, `late_delivery_base: 4.0`, `failed_job_penalty: -15.0`).
- **Impact**: A 1-minute-late delivery receives `+7.95` and remains strictly positive until `lateness >= 160` minutes (`8.0 / 0.05`). Even at `late_floor = -4.0`, late delivery still beats `failed_job_penalty = -35.0` by `+31.0`, under-penalizing moderate lateness.
- **Severity**: **High**
- **Planned Fix (Phase 5 / Reward v2)**: Make late-delivery net value strictly below on-time delivery and strictly decreasing in lateness (turning negative quickly via config-calibrated `late_fraction`, `late_base`, `late_per_min`, `late_cap`), and unify `config.py` defaults with YAML.

### 1.2 Double penalty for energy
- **Status**: **Confirmed**
- **Evidence**:
  - `configs/nagpur.yaml` lines 107–108: `energy_cost_per_inr: -0.18`, `energy_used_per_kwh: -0.80`.
  - `voltfleet/env/fleet_env.py` lines 505–506:
    - `e_cost = deltas["energy_cost_inr"] * rw.energy_cost_per_inr + ...`
    - `e_used = deltas["energy_used_kwh"] * rw.energy_used_per_kwh`
- **Impact**: Propulsion energy is penalized once when consumed (`-0.80 / kWh`) and again when replenished via grid electricity (`-0.18 / INR ≈ -1.17 to -2.35 / kWh` at `6–12 INR/kWh` and `0.92` efficiency).
- **Severity**: **Medium**
- **Planned Fix (Phase 5 / Reward v2)**: Use electricity operating cost in INR as the single primary energy objective, with an optional `sustainability_kwh_weight` defaulting to `0.0`.

### 1.3 Inconsistent safety margins
- **Status**: **Confirmed**
- **Evidence**:
  - `configs/nagpur.yaml` lines 25–28: `safe_reserve_frac: 0.15`, `charger_margin_frac: 0.03`, `forced_charge_buffer_frac: 0.10`.
  - `voltfleet/sim/engine.py` lines 345–347 (`is_job_feasible` requires `0.15` reserve + nearest charger reachability), lines 361–362 (`is_charger_feasible` allows arriving at charger with `0.03` reserve), lines 1079–1080 (Safety Rule 4 triggers forced charge at `0.15 + 0.10 = 0.25`), line 892 (mid-route `TO_DROP` emergency detour triggers below `0.03`).
- **Impact**: A van can drop to `3%` usable SoC on a charger detour while jobs require `15%`, and idle vans force-charge at `25%` even when a nearby charger is `2%` away.
- **Severity**: **High**
- **Planned Fix (Phase 3 / Section 4)**: Replace with a single config-driven `planning_reserve = max(0.10 * usable_capacity, uncertainty_buffer)` for jobs, chargers, and forced-charge triggers, keeping `emergency_margin` strictly for mid-trip diversions.

### 1.4 Zero strandings may only show the safety layer works
- **Status**: **Confirmed**
- **Evidence**:
  - `voltfleet/env/fleet_env.py` lines 293–332 (`action_masks()` filters out infeasible jobs/chargers).
  - `voltfleet/sim/engine.py` lines 848–849 (mid-segment clamp `if v.energy_kwh - seg_e < 0.0: seg_e = max(0.0, v.energy_kwh - 0.01 * v.usable_capacity_kwh)` silently prevents stranding!), lines 872–909 (mid-route release/detour), lines 1079–1091 (`forced_charges`).
  - `runs/ppo_v5/eval_summary.md` line 9–10: even `random_valid` gets `0` strandings (`1.81` forced charges/ep), while `ppo` averages `2.26` forced charges/ep across 200 seeds (and `3.3` forced charges/ep on seeds `20000..20019`).
  - **Measured mask dependence (seeds `20000..20019`, `5,329` decisions)**: PPO's unconstrained argmax logit selects a masked-out (invalid/unsafe) action **`78.5%` (`4,183 / 5,329`)** of the time, confirming that safety relies heavily on `action_masks()` and forced-charge fallbacks.
- **Impact**: `0 strandings` is guaranteed by the action mask, forced-charge fallback, and mid-segment clamp (`engine.py:848`), not by learned policy foresight. Neither `masked_action_hit_rate` nor raw unsafe-choice attempts are currently logged.
- **Severity**: **High**
- **Planned Fix**: Report `strandings`, `forced_charges`, `masked_action_hit_rate`, and raw unsafe-choice rate separately; expose true stranding risk when ground-truth energy diverges from planned nominal energy.

### 1.5 Rolling decisions
- **Status**: **Confirmed** (Decisions happen only on `VAN_FREE`, not at route/disruption events)
- **Evidence**:
  - `voltfleet/sim/engine.py` lines 731–1097 (`run_until_decision()`): `pending_decision_van_id` is ONLY set inside `elif etype == "VAN_FREE":` (lines 1093–1094).
  - At `ROUTE_SEGMENT` (lines 833–924), `ARRIVE_PICKUP` (lines 779–832), `traffic_incident`, `road_closure`, and `urgent_job` (`_handle_disruption_start`, lines 546–674), the policy is NOT re-invoked for en-route vans; hardcoded safety rules release/detour instead (lines 792–809, 872–909).
- **Severity**: **Medium**
- **Planned Fix**: Add configurable rolling-horizon replanning triggers and fixed-tick vs event-driven comparison.

### 1.6 Split-job and parcel transfer
- **Status**: **Confirmed** (Physical & accounting gaps)
- **Evidence**:
  - `voltfleet/sim/engine.py` lines 675–719 (`split_divisible_job` creates `J_A` and `J_B` at 50%/50% and marks parent `SPLIT`), lines 597–611 (`van_breakdown` snaps `v.node_key` to `leg_from_key` or `leg_to_key` and mutates `job.pickup_key = v.node_key` with `0` transfer time).
  - `voltfleet/sim/metrics.py` lines 27–38 (`active_jobs = [j for j in jobs if j.status != "SPLIT"]`).
  - `voltfleet/env/fleet_env.py` lines 273–291 (`_is_half_split_feasible`), 584–595.
- **Impact**:
  1. Splitting 1 divisible order produces 2 independent child jobs in `done_jobs` and `on_time_rate`, inflating delivery count and allowing partial on-time credit even if the second half is late or failed.
  2. Splitting is fixed 50/50 only (fails if a `950 kg` job is matched with `500 kg` vans, or if a single van needs sequential multi-trips).
  3. Breakdown parcel transfer has `0` rendezvous/transfer duration and mutates `job.pickup_key` directly.
- **Severity**: **High**
- **Planned Fix (Phase 3)**: Track parent job completion as `max(part_completion_times)` (on-time only if all parts are on time), support general hub-level decomposition + `UNSERVICEABLE_WEIGHT` exclusion, and give breakdown rescues explicit transfer time and rescue job tracking.

### 1.7 Geo mode
- **Status**: **Confirmed**
- **Evidence**: `data/nagpur/places.json` (`"geo_mode": "fallback"`), `data/nagpur/nagpur.graphml` absent, `osmnx` not installed in `.venv` (`pyproject.toml` lines 31–33 optional only), `voltfleet/sim/geo.py` lines 71–103.
- **Impact**: All distances/times are `haversine * 1.35` at `22 km/h` ±5% seeded noise (`492 × 492`), and display polylines are straight lines.
- **Severity**: **High**
- **Planned Fix (Phase 2.5)**: Build OSM GraphML + Dijkstra matrices when online, lazily cache road polylines, and display a visible `"approximate geography"` badge whenever `geo_mode == "fallback"`.

### 1.8 Mask freshness
- **Status**: **Partly**
- **Evidence**:
  - `voltfleet/env/fleet_env.py` lines 293–332 (`action_masks()`), lines 220–271 (`_refresh_candidates()`).
  - `voltfleet/api/sessions.py` lines 70–72 (`advance()` uses cached `sess.obs` without refreshing candidates if `disrupt_session` or `add_job` ran right before `advance()`), whereas `tick()` (lines 115–117) does call `_refresh_candidates()` + `_build_obs()`.
  - `fleet_env.py` lines 318–320: `action_masks()` checks `cand_charge_then_job[idx] is not None`, but does not re-verify `opt[0].operational` if a `charger_outage` happened after `_refresh_candidates()`!
- **Severity**: **Medium**
- **Planned Fix**: Refresh/verify candidates and `cand_charge_then_job[idx][0].operational` inside `action_masks()` and after `inject_event()`.

### 1.9 Discounting
- **Status**: **Confirmed**
- **Evidence**: `configs/train_stages.yaml` line 9 (`gamma: 0.99`), `voltfleet/env/fleet_env.py` lines 530–615.
- **Measured Impact (20 held-out seeds `20000..20019`, 5,329 PPO decisions)**:
  - Inter-decision `dt_min`: **mean = `3.17 min`**, **median = `0.99 min`**, **p95 = `10.47 min`**, **max = `93.20 min`**.
  - **`33.59%` of transitions have `dt = 0.0 min`** (multiple vans freeing at the same timestamp), yet all receive identical `gamma = 0.99` discounting.
- **Severity**: **Medium**
- **Planned Fix (Phase 5 / 6.2)**: Benchmark fixed-tick decision intervals vs elapsed-time discounting (`gamma^(dt/dt_ref)`).

### 1.10 Observation design
- **Status**: **Confirmed**
- **Evidence**: `voltfleet/env/fleet_env.py` lines 23–30, 43 (`MAX_FLEET_SLOTS = 15`), 357–383 (240 floats ordered by `V01..V15`, zero-padded for `< 15` vans).
- **Impact**: Order-dependent slot encoding impairs permutation equivariance and leaves slots `N..14` zero-padded on smaller fleets.
- **Severity**: **Medium**
- **Planned Fix (Phase 5 / 6.4)**: Ablate permutation-invariant fleet features (or DeepSets/attention pooling) against the 409-dim vector, plus missing lookahead features (next 2h tariff, urgent count, time to latest start, distance to home hub).

### 1.11 Human-feedback labeling
- **Status**: **Confirmed**
- **Evidence**: `voltfleet/rl/human_feedback.py` lines 20–21 (`MINOR_EDIT_WEIGHT = 0.35`, `MAJOR_EDIT_WEIGHT = 1.0`), 118–232 (`kl_coef = 0.25`), `voltfleet/sim/planner_engine.py` lines 318–385.
- **Impact**: Recent updates added step-sequence editing (`charge -> work` vs `work -> charge`), invalid-mask filtering, and KL anchoring (`0.25`) so minor edits don't overwrite the core RL policy. However, there is still **no empirical proof** via held-out rollout evaluation that supervised BC on overrides improves delivery or cost KPIs.
- **Severity**: **Medium**
- **Planned Fix**: Shadow-evaluate adapted policies on validation seeds before promotion and use neutral edit taxonomy rather than assuming every override is a policy mistake.

### 1.12 Model selection metric
- **Status**: **Confirmed**
- **Evidence**: `scripts/train.py` line 132: `composite = mean_ot - (mean_cost / 5000.0) if total_strand == 0.0 else -999.0`.
- **Impact**: `5000.0` is an arbitrary constant regardless of fleet/job count (`small` vs `large`), so cost scaling varies wildly across curriculum stages.
- **Severity**: **High**
- **Planned Fix (Phase 5 / 6.5)**: Normalize cost by `cost_of_nearest` on the same validation seeds: `mean_ot - w * (mean_cost / mean_cost_nearest)`.

### 1.13 Evaluation rigor
- **Status**: **Partly**
- **Evidence**: `scripts/evaluate.py` lines 27–31, 52–61, 221–274 computes bootstrap 95% CI, paired counts, and `kwh_per_delivery`, **but** pools all 200 seeds across `small`/`medium`/`large` into a single summary table without per-preset breakdown, lacks scarcity presets, lacks an OR-Tools/optimization baseline, and `HeuristicPlanner` (`voltfleet/planners/heuristic.py` lines 65–117) trails `NearestPlanner` by `16.79` percentage points (`68.75%` vs `85.54%`) because it multiplies energy by `10.0` (`score = slack + 10.0*(e1+e2)`) and triggers charging early (`soc_after < 0.30 and van.soc < 0.45`) while ignoring deadlines.
- **Severity**: **Medium**
- **Planned Fix (Phase 4 & 5)**: Fix `HeuristicPlanner`, add OR-Tools VRPTW+energy baseline, and evaluate per difficulty preset with paired stats and cost per completed delivery.

### 1.14 Dashboard coverage
- **Status**: **Confirmed**
- **Evidence**: `voltfleet/web/index.html` (445 lines) & `voltfleet/api/main.py` (762 lines).
- **Impact**: Prototype dashboard covers live map simulation, disruptions, and interactive step-sequence plan editing, **but lacks**: per-vehicle energy efficiency & charging efficiency KPI cards, dedicated driver mobile UI (only JSON endpoint `/driver/{run_id}/{van_id}/state`), CSV order import, side-by-side policy comparison UI (only `POST /compare`), and provenance badges (`assumed` / `fallback` / `predicted`) on every metric.
- **Severity**: **Medium–High**
- **Planned Fix (Phases 6–13)**: Add policy comparison UI, CSV import, driver view, provenance badges, and full KPI suite.

---

## 2. Hard-Coded Constants Inventory

| Constant / Parameter | Value | File & Line | Source Tag | Calibration / Replacement Plan |
|---|---|---|---|---|
| Urban fallback speed | `22.0 km/h` | `configs/nagpur.yaml:9`, `scripts/build_nagpur_data.py:263` | `assumed` | Replace with OSM edge speeds + Traffic v2 hourly profile |
| Fallback circuity factor | `1.35` | `configs/nagpur.yaml:8`, `scripts/build_nagpur_data.py:262` | `assumed` | Replace with OSM Dijkstra road path lengths |
| Fallback matrix noise | `Uniform(0.95, 1.05)` | `scripts/build_nagpur_data.py:283` | `assumed` | Remove once OSM Dijkstra matrices are built |
| Customer sampling | `40` pts/area, `1.2 km` radius, `12` areas | `configs/nagpur.yaml:10-11`, `scripts/build_nagpur_data.py:30-43, 149-150` | `placeholder` | Allow CSV order import / real demand coordinates |
| Hubs (3) & hub weights | `[0.5, 0.3, 0.2]` | `scripts/build_nagpur_data.py:24-28`, `voltfleet/sim/scenario.py:114` | `placeholder` | Move to scenario/city data config |
| Chargers (9) & plugs | C1–C9 coords & AC `7.2 kW` / DC `30, 60 kW` | `scripts/build_nagpur_data.py:45-119` | `placeholder` | Move to station catalog config with site kW caps |
| Operating day & service | `06:00–22:00` (`960 m`), pickup `5.0 m`, drop `5.0 m` | `configs/nagpur.yaml:14-18` | `assumed` | Keep in config tagged `assumed` |
| Vehicle specs (3 types) | `10/21/40 kWh`, `0.09/0.14/0.20 kWh/km`, `500/750/1000 kg`, DC `20/40/60`, AC `3.3/7.2/7.2` | `configs/nagpur.yaml:29-50` | `assumed` | Replace with datasheet longitudinal physics parameters (`curb_mass`, `C_rr`, `C_d`, `A`, `eta_drive`, `eta_regen`, `P_aux`, rated range) |
| Payload energy factor | `0.00006 kWh/(km·kg)` | `configs/nagpur.yaml:53` | `assumed` | Replace with longitudinal physics model (`m = curb_mass + payload_kg`) |
| Temperature factor | `1.0` | `configs/nagpur.yaml:54` | `assumed` | Replace with piecewise summer/ambient multiplier |
| Traffic TOD schedule | `[0-120:1.0, 120-300:1.4, 300-660:1.2, 660-840:1.5, 840-900:1.2, 900-960:1.0]` | `configs/nagpur.yaml:64-70` | `assumed` | Move to `data/nagpur/traffic_profile.json` (`weekday`/`weekend`/weather) |
| Incident multiplier | `1.8` | `configs/nagpur.yaml:71` | `assumed` | Keep tagged `assumed` in scenario/traffic config |
| Road closure detour default | `1.6` | `voltfleet/sim/engine.py:555` | `assumed` | Reroute on graph without closed edges (fallback detour tagged `assumed`) |
| Tariffs & DC premium | Night `6.0`, Day `8.0`, Peak `10.0`, DC `+2.0` INR/kWh | `configs/nagpur.yaml:75-78` | `assumed` | Tag MSEDCL tariff schedule / `assumed` in config |
| Charging taper | Taper start `0.80` SoC, end frac `0.25`, useful limit `0.95`, eff `0.92` | `configs/nagpur.yaml:81-84` | `assumed` | Parametrize per vehicle/charger type in config |
| Stress proxy weights | Deep `<0.20` (`2.0`), High `>0.90` (`1.0`), DC `>1C` (`0.5`) | `configs/nagpur.yaml:87-91` | `assumed` | Label strictly "stress proxy" in config & UI |
| Safety margins | `safe_reserve: 0.15`, `charger_margin: 0.03`, `forced_buffer: 0.10`, `charge_target: 0.80` | `configs/nagpur.yaml:25-28` | `assumed` | Unify into `planning_reserve` + `uncertainty_buffer` + `emergency_margin` |
| RL candidate window & wait | `k_jobs: 8`, `m_chargers: 4`, `max_consecutive_waits: 6`, `wait_step_minutes: 10.0` | `configs/nagpur.yaml:94-98` | `assumed` | Ablate in Phase 5 |
| RL charge targets | Quick `0.55`, Full `0.85`, CTD range `0.50..0.95` (`+0.03` pad) | `voltfleet/env/fleet_env.py:187, 562, 567` | `assumed` | Move to config and ablate |
| Reward weights | `on_time: 25`, `late_base: 8`, `late_min: 0.05`, `late_floor: -4`, `urgent: 10`, `failed: -35`, `cost_inr: -0.18`, `kwh: -0.80`, etc. | `configs/nagpur.yaml:101-116` (diverges from `voltfleet/sim/config.py:101-116`) | `assumed` | Replace with Reward v2 in INR-equivalent cost |
| Scenario distributions | Morning `0.50–0.60`, urgent `10%`, divisible `10%`, log-normal `exp(N(3.4, 0.9))` (`2–300 kg`), slack `30–60` / `45–180 m`, hard case `0.20`, breakdown `0.6 * disruption_prob` | `voltfleet/sim/scenario.py:127-293` | `assumed` | Parameterize per difficulty preset (`easy`..`stress`) in config |
| Van health & consumption noise | Health `0.90–1.00`, scale `0.90–1.10`, start SoC `0.60–1.00` (or `0.25–0.45`) | `voltfleet/sim/scenario.py:163-168` | `assumed` | Separate nominal planning parameters from ground-truth execution perturbation |
| Route segmentation | `n_segs = clamp(1, 4, ceil(base_t / 12.0))` | `voltfleet/sim/engine.py:1117` | `assumed` | Align with road polyline segments |
| Heuristic queue estimate | `15.0 min` per queued van `/ n_plugs` | `voltfleet/planners/heuristic.py:26`, `fleet_env.py:211, 452` | `assumed` | Compute from remaining charging times of occupied/queued vans |
| Human feedback weights | `MINOR_EDIT_WEIGHT = 0.35`, `MAJOR_EDIT_WEIGHT = 1.0`, `kl_coef = 0.25` | `voltfleet/rl/human_feedback.py:20-21, 125` | `assumed` | Keep behind shadow-evaluation gate |

---

## 3. Irrelevant or Over-Built Parts Assessment

| Feature | Assessment | Recommendation | Rationale |
|---|---|---|---|
| `battery_drop` synthetic disruption (`engine.py:652-674`, `index.html:75`) | Unrealistic instant telemetry teleport (`-15%` SoC in 0 seconds) not grounded in EV physics or the PS | **Simplify / replace** | Better modeled as energy-model prediction error (`consumption_scale` / HVAC load / traffic mismatch) in Phase 4/10 rather than an instantaneous SoC cliff. |
| Split actions as raw RL discrete slots (`25..32` in `FleetEnv`) | Hardcodes 50/50 split inside PPO action space while inflating action count (`33`) and breaking job-level on-time accounting | **Remove from RL actions; move to Phase 3 deterministic feasibility/decomposition** | Hub-level package splitting (multi-trip or multi-van) belongs in the deterministic feasibility/decomposition layer before dispatch, with parent-level completion tracking. |
| Mid-segment silent energy clamp (`engine.py:848-849`) | Masks real stranding bugs when ground truth differs from nominal planning | **Remove under ground-truth execution (or record true stranding)** | Silent clamping hides unsafe plans; only hard pre-dispatch safety checks should prevent strandings. |
| `human_feedback.py` fixed severity BC (`0.35` / `1.0`) | Over-built relative to unvalidated impact (`0` empirical proof that BC on overrides improves KPIs) | **Simplify / gate behind shadow validation** | Keep the plan approval & edit UI (`Propose -> Modify -> Approve -> Dispatch`), log overrides cleanly, and only promote adapted checkpoints when validation KPIs improve. |
