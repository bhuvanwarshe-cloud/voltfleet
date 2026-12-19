"""Evaluate policies under +-10% and +-20% energy-model mismatch & stochastic traffic execution noise."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.ppo_policy import PPOPlanner
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator


def run_uncertainty_sweep(
    scales: Optional[List[float]] = None,
    num_seeds: int = 30,
    start_seed: int = 20000,
    preset_name: str = "balanced",
    model_path: Optional[Path] = None,
    vecnorm_path: Optional[Path] = None,
    out_dir: Path = Path("runs/eval_uncertainty"),
) -> Path:
    scales = scales or [0.80, 0.90, 1.00, 1.10, 1.20]
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)
    p_cfg = cfg.presets[preset_name]

    ppo_planner = None
    if model_path is not None and model_path.exists():
        ppo_planner = PPOPlanner(model_path, vecnorm_path=vecnorm_path, deterministic=True)

    policies = ["nearest", "heuristic", "rolling_horizon"]
    if ppo_planner is not None:
        policies.append("ppo")

    rows: List[Dict[str, Any]] = []
    for scale in scales:
        for i in range(num_seeds):
            seed = start_seed + i
            scen = gen.generate(
                seed=seed,
                num_vans=p_cfg.num_vans,
                num_jobs=p_cfg.num_jobs,
                num_chargers=p_cfg.num_chargers,
                traffic_variation=True,
                disruption_prob=p_cfg.disruption_prob,
                hard_case_prob=p_cfg.hard_case_prob,
            )
            for pol in policies:
                if pol == "ppo":
                    env = FleetEnv(
                        cfg=cfg,
                        geo=geo,
                        fixed_scenario=scen,
                        exec_energy_scale=scale,
                        exec_traffic_noise=True,
                        allow_empirical_stranding=True,
                    )
                    obs, _ = env.reset(seed=scen.seed, options={"scenario": scen})
                    done = False
                    while not done:
                        mask = env.action_masks()
                        act = ppo_planner.act(obs, mask, env)
                        obs, _, term, trunc, info = env.step(act)
                        done = term or trunc
                    kpis = info["kpis"]
                else:
                    sim = FleetSimulator(
                        geo,
                        cfg,
                        scen,
                        exec_energy_scale=scale,
                        exec_traffic_noise=True,
                        allow_empirical_stranding=True,
                    )
                    pl = (
                        NearestPlanner()
                        if pol == "nearest"
                        else (HeuristicPlanner() if pol == "heuristic" else RollingHorizonPlanner(oracle=False))
                    )
                    kpis = sim.run_episode(pl.decide_sim)

                rows.append(
                    {
                        "exec_energy_scale": scale,
                        "seed": seed,
                        "policy": pol,
                        "on_time_rate": kpis["on_time_rate"],
                        "energy_cost_inr": kpis["energy_cost_inr"],
                        "strandings": kpis["strandings"],
                        "stranded_episode": 1.0 if kpis["strandings"] > 0 else 0.0,
                        "forced_charges": kpis["forced_charges"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "uncertainty_episodes.csv", index=False)

    summary = (
        df.groupby(["exec_energy_scale", "policy"], as_index=False)
        .agg(
            on_time_mean=("on_time_rate", "mean"),
            cost_mean=("energy_cost_inr", "mean"),
            stranding_prob=("stranded_episode", "mean"),
            strandings_total=("strandings", "sum"),
            forced_charges_mean=("forced_charges", "mean"),
        )
        .round(4)
    )
    summary.to_csv(out_dir / "uncertainty_summary.csv", index=False)

    md_lines = [
        f"# Plan/Execute Mismatch Uncertainty Sweep ({preset_name}, {num_seeds} seeds)\n",
        "Planner uses nominal 1.0x model; execution applies `exec_energy_scale` + lognormal traffic noise with `allow_empirical_stranding=True`.\n",
        "| Scale | Policy | On-time | Cost (INR) | Empirical Stranding Prob | Total Strandings | Forced Charges |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        md_lines.append(
            f"| {r['exec_energy_scale']:.2f} | {r['policy']} | {r['on_time_mean']*100:.2f}% | "
            f"INR {r['cost_mean']:.1f} | {r['stranding_prob']*100:.2f}% | {int(r['strandings_total'])} | {r['forced_charges_mean']:.2f} |"
        )
    (out_dir / "uncertainty_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return out_dir / "uncertainty_summary.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--preset", type=str, default="balanced")
    parser.add_argument("--model", type=Path, default=Path("runs/ppo_v5/best_model/best_model.zip"))
    parser.add_argument("--vecnorm", type=Path, default=Path("runs/ppo_v5/best_model/vecnorm.pkl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval_uncertainty"))
    args = parser.parse_args()
    out = run_uncertainty_sweep(
        num_seeds=args.num_seeds,
        preset_name=args.preset,
        model_path=args.model,
        vecnorm_path=args.vecnorm,
        out_dir=args.out_dir,
    )
    print(f"Uncertainty report written to {out}")


if __name__ == "__main__":
    main()
