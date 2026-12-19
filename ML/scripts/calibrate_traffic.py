"""Generate or calibrate Nagpur traffic_profile.json (offline parametric fallback or OD API calibration)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List


def build_parametric_traffic_profile() -> Dict[str, Any]:
    """Generate a parametric 24h weekday/weekend speed_factor[road_class][zone][hour] profile."""
    road_classes = {
        "arterial": {"free_flow_kmh": 42.0},
        "collector": {"free_flow_kmh": 30.0},
        "local": {"free_flow_kmh": 22.0},
    }

    def _hourly_factor(hour: int, zone: int, day_type: str, rclass: str) -> float:
        # Morning peak 08:00-11:00, evening peak 17:00-20:00 (Nagpur hours)
        if day_type == "weekday":
            if 8 <= hour < 11:
                base = 0.64  # ~1.56x slower
            elif 17 <= hour < 20:
                base = 0.58  # ~1.72x slower
            elif 11 <= hour < 17:
                base = 0.78
            elif 20 <= hour < 22:
                base = 0.84
            else:
                base = 0.96
        else:
            if 11 <= hour < 14 or 18 <= hour < 21:
                base = 0.74
            elif 8 <= hour < 11 or 14 <= hour < 18:
                base = 0.85
            else:
                base = 0.98

        # Slight zone/road-class differences (Sitabuldi zone 0 busiest)
        zone_adj = {0: 0.95, 1: 1.03, 2: 1.00}.get(zone, 1.0)
        class_adj = {"arterial": 1.02, "collector": 1.00, "local": 0.96}.get(rclass, 1.0)
        return round(max(0.30, min(1.0, base * zone_adj * class_adj)), 4)

    profiles: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for day_type in ("weekday", "weekend"):
        profiles[day_type] = {}
        for rclass in road_classes:
            profiles[day_type][rclass] = {}
            for zone in range(3):
                profiles[day_type][rclass][str(zone)] = [
                    _hourly_factor(h, zone, day_type, rclass) for h in range(24)
                ]

    return {
        "version": "traffic_v2_parametric_1",
        "source": "uncalibrated_assumption",
        "note": "Parametric weekday/weekend morning+evening peak profile; supply routing API key to calibrate against live departure-time samples.",
        "road_classes": road_classes,
        "weather_multipliers": {
            "normal": 1.0,
            "monsoon": 0.78,
            "festival": 0.72,
        },
        "profiles": profiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or calibrate data/nagpur/traffic_profile.json.")
    parser.add_argument("--out", type=Path, default=Path("data/nagpur/traffic_profile.json"))
    parser.add_argument("--api-key-env", type=str, default="VOLTFLEET_TRAFFIC_API_KEY")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if api_key:
        print(f"API key detected in {args.api_key_env}, but no external provider client is configured in offline repo; generating parametric profile.")
    profile = build_parametric_traffic_profile()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"Saved traffic profile ({profile['source']}) to {args.out}")


if __name__ == "__main__":
    main()
