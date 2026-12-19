# VoltFleet Assumptions & Provenance (`docs/ASSUMPTIONS.md`)

All parameters in VoltFleet carry an explicit `source` tag (`datasheet`, `calibrated`, `assumed`, `placeholder`, or `uncalibrated_assumption`). Unless marked `datasheet` or `calibrated`, values are simulated assumptions and are surfaced as `assumed` / `approximate geography` in the API and UI.

---

## 1. Geography & Road Network (`scripts/build_nagpur_data.py`, `voltfleet/sim/geo.py`)
- **City centre** (`assumed`): Sitabuldi, Nagpur (`21.1458, 79.0882`), radius `12 km`.
- **Hubs (3)** (`placeholder`): Sitabuldi Hub (`H1`), MIHAN Hub (`H2`), Kamptee Road Hub (`H3`).
- **Chargers (9)** (`placeholder`): `C1–C9` approximate coordinates and AC (`7.2 kW`) / DC (`30, 60 kW`) plug configurations.
- **Customer areas (12)** (`placeholder`): 40 sampled points within `1.2 km` around each of 12 Nagpur neighbourhoods (`480` nodes).
- **Offline fallback** (`assumed`): When OpenStreetMap GraphML is unavailable (`geo_mode: "fallback"`), distances use `haversine_km * 1.35` with `±5%` seeded noise (`22 km/h` base fallback speed). The API and UI visibly mark this as **Approximate Geography**.

## 2. Fleet Specifications (`configs/nagpur.yaml`)
- **e-cargo-3w** (`calibrated` to `110 km` rated range): `10 kWh`, `500 kg` payload, `480 kg` curb mass, `c_rr=0.03873`, `c_d=0.55`, `A=2.0 m²`, `eta_drive=0.85`, `eta_regen=0.0` (3-wheelers modeled without regen), `aux=0.18 kW`, `max_speed=45 km/h`, `20 kW` DC / `3.3 kW` AC.
- **small-e-van** (`calibrated` to `154 km` rated range): `21 kWh`, `750 kg` payload, `1250 kg` curb mass, `c_rr=0.02537`, `c_d=0.44`, `A=2.7 m²`, `eta_drive=0.88`, `eta_regen=0.55` (max `15 kW`), `aux=0.45 kW`, `max_speed=65 km/h`, `40 kW` DC / `7.2 kW` AC.
- **e-van** (`calibrated` to `200 km` rated range): `40 kWh`, `1000 kg` payload, `1750 kg` curb mass, `c_rr=0.02778`, `c_d=0.42`, `A=3.4 m²`, `eta_drive=0.88`, `eta_regen=0.60` (max `25 kW`), `aux=0.65 kW`, `max_speed=70 km/h`, `60 kW` DC / `7.2 kW` AC.
- **Starting SoC & Health** (`assumed`): Start SoC `Uniform(60%, 100%)` (or `[25%, 45%]` for 25% of fleet in hard-low-SoC scenarios); battery health `Uniform(0.90, 1.00)`.

## 3. Energy Model v2 (`voltfleet/sim/energy.py`, `scripts/calibrate_energy.py`)
- **Longitudinal physics (`physics_v2`, `calibrated`)**:
  - `P_wheel = (m*g*C_rr*cos(theta) + 0.5*rho*C_d*A*v^2 + m*g*sin(theta) + m*a) * v`, where `m = curb_mass + payload_kg` and `theta = 0` by default (flat Nagpur terrain).
  - `P_bat = P_wheel / eta_drive` (`>= 0`) or `max(-regen_max, P_wheel * eta_regen)` (`< 0`).
  - Stop-start urban congestion term (`assumed`): below `28 km/h`, adds kinetic acceleration losses proportional to `2.2 * (1 - v/28)` stops/km.
  - Piecewise ambient temperature multiplier (`assumed`): nominal `1.0` (`18–32°C`), summer `32–40°C` (`1.35×` aux, `1.05×` eff), extreme `>40°C` (`1.70×` aux, `1.12×` eff).
- **Telematics residual hook**: `ResidualCorrection` fits ONLY on measured telematics CSVs (`data/nagpur/sample_telematics_synthetic.csv` is **explicitly labeled synthetic** for testing; real telematics data is required for a production residual model).

## 4. Traffic Model v2 (`data/nagpur/traffic_profile.json`, `voltfleet/sim/traffic.py`)
- **Parametric hourly profile** (`uncalibrated_assumption`): `speed_factor[road_class][zone][hour]` for `weekday` and `weekend`, `road_classes` (`arterial: 42`, `collector: 30`, `local: 22 km/h`), and weather variants (`normal: 1.0`, `monsoon: 0.78`, `festival: 0.72`).
- **Execution noise** (`assumed`): optional lognormal travel-time noise `execution_noise_sigma` (`0.0` default for deterministic tests; `> 0` for plan/execute mismatch testing).

## 5. Charging v2, Tariff & Stress Proxy (`voltfleet/sim/charging.py`, `voltfleet/sim/energy.py`)
- **Tariff** (`assumed`): Night `6 INR/kWh`, Day `8 INR/kWh`, Peak (`18:00–22:00`) `10 INR/kWh`, DC premium `+2 INR/kWh`, optional site demand charge (`150 INR/kW`, off by default).
- **Charging curve** (`assumed`): `0.92` efficiency, constant power up to `80%` SoC (`taper_start_soc`), linear taper down to `25%` at `100%` SoC, capped by `min(plug_kw, van_max_kw, site_available_kw)`.
- **Battery stress proxy & optional fade proxy** (`assumed`): Stress proxy is a heuristic penalty (`deep_discharge <20%`, `high_soc >90%`, `DC >1C`), **not** a validated electrochemical degradation model. Optional `estimate_capacity_fade_frac` (Arrhenius + cycle-depth/C-rate form inspired by Wang et al. 2011 / Schmalstieg et al. 2014) is disabled by default (`enable_capacity_fade_proxy: false`).

## 6. Operations & Safety Margins (`configs/nagpur.yaml`)
- **Operating day** (`assumed`): `06:00–22:00` (`960 min`), `5 min` pickup load, `5 min` drop service, `10 min` breakdown rescue transfer.
- **Safety margins** (`assumed`): `planning_reserve_frac = 0.12`, `uncertainty_k = 0.10`, `uncertainty_fixed_soc = 0.02`, `emergency_margin_frac = 0.03` (legacy `safe_reserve_frac = 0.15` kept synced).
