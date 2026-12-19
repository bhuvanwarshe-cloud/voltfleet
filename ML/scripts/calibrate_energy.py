"""Calibrate physics-based longitudinal EV energy parameters to match rated datasheet range."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import yaml
from scipy.optimize import brentq

from voltfleet.sim.config import VoltFleetConfig, load_config
from voltfleet.sim.energy import EnergyModel


def calibrate_vehicle_c_rr(
    cfg: VoltFleetConfig,
    vtype_name: str,
    ref_speed_kmh: float = 25.0,
    ref_payload_kg: float = 100.0,
    ref_temp_c: float = 28.0,
) -> Dict[str, float]:
    """Solve for rolling resistance c_rr so reference-condition range equals rated_range_km."""
    vt = cfg.fleet.vehicle_types[vtype_name]
    model = EnergyModel(cfg.energy)
    target_kwh_per_km = vt.battery_kwh / vt.rated_range_km

    def residual(c_rr: float) -> float:
        cand = vt.model_copy(update={"c_rr": float(c_rr)})
        pred = model.predict(
            segment_km=1.0,
            vehicle=cand,
            load_kg=ref_payload_kg,
            speed_kmh=ref_speed_kmh,
            temp_c=ref_temp_c,
        )
        return pred - target_kwh_per_km

    c_rr_opt = float(brentq(residual, 0.004, 0.08, xtol=1e-6))
    cand_opt = vt.model_copy(update={"c_rr": round(c_rr_opt, 5)})
    pred_kwh_per_km = model.predict(1.0, cand_opt, ref_payload_kg, ref_speed_kmh, ref_temp_c)
    pred_range = vt.battery_kwh / max(pred_kwh_per_km, 1e-9)
    err_pct = abs(pred_range - vt.rated_range_km) / vt.rated_range_km * 100.0
    return {
        "c_rr": round(c_rr_opt, 5),
        "kwh_per_km_ref": round(pred_kwh_per_km, 5),
        "predicted_range_km": round(pred_range, 2),
        "rated_range_km": vt.rated_range_km,
        "error_pct": round(err_pct, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate VoltFleet physics energy parameters to rated range.")
    parser.add_argument("--config", type=Path, default=Path("configs/nagpur.yaml"))
    parser.add_argument("--write", action="store_true", help="Write calibrated c_rr back into config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results: Dict[str, Dict[str, float]] = {}
    for vname in cfg.fleet.vehicle_types:
        results[vname] = calibrate_vehicle_c_rr(cfg, vname)
        r = results[vname]
        print(
            f"{vname:<12} c_rr={r['c_rr']:.5f}  ref_kwh/km={r['kwh_per_km_ref']:.4f}  "
            f"pred_range={r['predicted_range_km']:.1f} km (rated {r['rated_range_km']:.1f} km, err={r['error_pct']:.2f}%)"
        )

    if args.write:
        with args.config.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        for vname, r in results.items():
            raw["fleet"]["vehicle_types"][vname]["c_rr"] = r["c_rr"]
            raw["fleet"]["vehicle_types"][vname]["source"] = "calibrated"
        with args.config.open("w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
        print(f"Updated calibrated c_rr values in {args.config}")


if __name__ == "__main__":
    main()
