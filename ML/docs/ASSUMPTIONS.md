# VoltFleet Assumptions (Simulated Data)

All data, vehicle parameters, charger specifications, tariffs, and traffic profiles in this prototype are **simulated assumptions** calibrated to typical Indian last-mile EV specs. They are not real-world measurements.

## 1. Geography & Road Network (`scripts/build_nagpur_data.py`)
- **City centre**: Sitabuldi, Nagpur (`21.1458, 79.0882`), radius `12 km`.
- **Hubs (3)**: Sitabuldi Hub (`H1`), MIHAN Hub (`H2`), Kamptee Road Hub (`H3`) — approximate coordinates snapped to nearest road node.
- **Customer areas (12)**: Dharampeth, Sadar, Itwari, Manish Nagar, Wardhaman Nagar, Hingna Road, Trimurti Nagar, Ramdaspeth, Pratap Nagar, Kalamna, Besa, Bajaj Nagar. ~40 points sampled within `1.2 km` radius around each centre (~480 customer nodes).
- **Offline fallback**: If OpenStreetMap download via OSMnx fails or is unavailable, distances are computed as `haversine_km * 1.35` (urban circuity factor) with `22 km/h` mean urban speed and small seeded noise (`±5%`).

## 2. Fleet Specifications (`configs/nagpur.yaml`)
- **e-cargo 3-wheeler** (default 5): `10 kWh` battery, `0.09 kWh/km` base consumption, `500 kg` payload, `20 kW` max DC, `3.3 kW` max AC.
- **small e-van** (default 5): `21 kWh` battery, `0.14 kWh/km` base consumption, `750 kg` payload, `40 kW` max DC, `7.2 kW` max AC.
- **e-van** (default 2): `40 kWh` battery, `0.20 kWh/km` base consumption, `1000 kg` payload, `60 kW` max DC, `7.2 kW` max AC.
- **Starting SoC**: Uniform `[60%, 100%]` (randomized per episode; 25% of vans may start low `[25%, 45%]` in hard scenarios).
- **Battery health**: Uniform `[0.90, 1.00]`; `usable_capacity = nominal_capacity * health`.
- **Configurable fleet size**: `3` to `15` vans.

## 3. Energy & Traffic Model
- **Leg energy**: `dist_km * (base_kwh_per_km + payload_factor * payload_kg) * traffic_factor(t, zone) * temp_factor`.
  - `payload_factor = 0.00006 kWh/(km*kg)` (assumption).
  - `temp_factor = 1.0` default.
  - Van-to-pickup leg uses `payload = 0`; pickup-to-drop leg uses `job.weight_kg`.
- **Time-of-day traffic multiplier**:
  - `06:00–08:00`: `1.0`
  - `08:00–11:00`: `1.4` (morning peak)
  - `11:00–17:00`: `1.2` (midday)
  - `17:00–20:00`: `1.5` (evening peak)
  - `20:00–21:00`: `1.2`
  - `21:00–22:00` & `22:00–06:00`: `1.0`
- **Traffic incidents**: Multiply travel time and energy by `1.8` for a random zone (nearest-hub cluster) for `30–60` minutes.

## 4. Charging, Tariff & Battery Stress
- **Tariff (INR/kWh)**:
  - Night (`22:00–06:00`): `6 INR/kWh`
  - Day (`06:00–18:00`): `8 INR/kWh`
  - Evening peak (`18:00–22:00`): `10 INR/kWh`
  - DC fast-charging premium: `+2 INR/kWh`
- **Charging curve**: `P = min(plug_kw, van_max_accept_kw)` up to `80%` SoC, tapering linearly from `100%` of `P` at `80%` SoC down to `25%` of `P` at `100%` SoC. Integrated in 1-minute steps.
- **Default charge target**: `80%` SoC (configurable).
- **Safe reserve**: `15%` of usable battery capacity, never planned below.
- **Battery stress score**: Simple proxy (NOT a physical electrochemical degradation model):
  - `2.0 * max(0, 0.20 - soc_min_of_leg)` (deep discharge)
  - `1.0 * (minutes_above_90pct / 60.0)` (high SoC dwell)
  - `0.5 * kwh_charged_by_dc_above_1C_equivalent` (fast-charge strain proxy)

## 5. Operations & Scenarios
- **Operating day**: `06:00` (`t=0`) to `22:00` (`t=960` minutes).
- **Service / pickup load time**: `5 minutes` each.
- **Jobs**: `2–300 kg` (log-normal), `50–60%` released at `06:00`, rest uniform until `18:00`; slack `45–180 min` (`10%` urgent with `30–60 min` slack).
