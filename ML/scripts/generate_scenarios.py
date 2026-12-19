"""Generate and save reproducible scenario JSON files and print Phase 3 baseline KPIs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.random_valid import RandomValidPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator


def run_baseline_benchmark(num_seeds: int = 50, start_seed: int = 10000) -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)

    planners = [
        ("nearest", lambda s: NearestPlanner()),
        ("heuristic", lambda s: HeuristicPlanner()),
        ("random_valid", lambda s: RandomValidPlanner(seed=s)),
    ]

    results: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in planners}

    for i in range(num_seeds):
        seed = start_seed + i
        scen = gen.generate(seed=seed)
        for name, factory in planners:
            planner = factory(seed)
            sim = FleetSimulator(geo, cfg, scen)
            kpis = sim.run_episode(planner.decide_sim)
            results[name].append(kpis)

    print(f"\n=== Phase 3 Baseline KPIs ({num_seeds} seeds: {start_seed}..{start_seed + num_seeds - 1}) ===")
    header = f"{'Policy':<14} {'OnTime%':>8} {'Cost(INR)':>10} {'kWh/Del':>9} {'Queue(m)':>9} {'Stress':>8} {'Forced':>7} {'Strand':>7}"
    print(header)
    print("-" * len(header))
    for name, _ in planners:
        rows = results[name]
        ot = np.mean([r["on_time_rate"] * 100 for r in rows])
        cost = np.mean([r["energy_cost_inr"] for r in rows])
        kwh_d = np.mean([r["kwh_per_delivery"] for r in rows])
        q_m = np.mean([r["charger_queue_minutes"] for r in rows])
        stress = np.mean([r["battery_stress_score"] for r in rows])
        forced = np.mean([r["forced_charges"] for r in rows])
        strand = np.sum([r["strandings"] for r in rows])
        print(f"{name:<14} {ot:8.2f} {cost:10.2f} {kwh_d:9.3f} {q_m:9.2f} {stress:8.2f} {forced:7.2f} {strand:7.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scenarios and benchmark baselines.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional dir to save sample JSON scenarios")
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=10000)
    args = parser.parse_args()

    if args.save_dir is not None:
        cfg = load_config("configs/nagpur.yaml")
        geo = NagpurGeo("data/nagpur")
        gen = ScenarioGenerator(geo, cfg)
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for s in range(args.start_seed, args.start_seed + min(10, args.num_seeds)):
            scen = gen.generate(seed=s)
            scen.save_json(args.save_dir / f"scenario_{s}.json")
        print(f"Saved sample scenarios to {args.save_dir}")

    run_baseline_benchmark(num_seeds=args.num_seeds, start_seed=args.start_seed)


if __name__ == "__main__":
    main()
