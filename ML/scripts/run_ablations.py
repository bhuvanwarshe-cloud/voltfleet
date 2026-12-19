"""Run controlled RL ablations (Section 6.2 time-discounting & Section 6.4 obs/actions/architecture)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from scripts.train import train
from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.ppo_policy import PPOPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator


def eval_checkpoint(
    model_path: Path,
    vecnorm_path: Path,
    env_overrides: Dict[str, Any],
    num_seeds: int = 40,
    start_seed: int = 20000,
) -> Dict[str, float]:
    cfg = load_config("configs/nagpur.yaml")
    cfg.env = cfg.env.model_copy(update=env_overrides)
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)
    planner = PPOPlanner(model_path, vecnorm_path=vecnorm_path, deterministic=True)
    presets = list(cfg.presets.keys())

    ots, costs, forceds, strands, dts = [], [], [], [], []
    for i in range(num_seeds):
        seed = start_seed + i
        p_cfg = cfg.presets[presets[i % len(presets)]]
        scen = gen.generate(
            seed=seed,
            num_vans=p_cfg.num_vans,
            num_jobs=p_cfg.num_jobs,
            num_chargers=p_cfg.num_chargers,
            traffic_variation=True,
            disruption_prob=p_cfg.disruption_prob,
            hard_case_prob=p_cfg.hard_case_prob,
        )
        env = FleetEnv(cfg=cfg, geo=geo, fixed_scenario=scen)
        obs, _ = env.reset(seed=seed, options={"scenario": scen})
        done = False
        while not done:
            mask = env.action_masks()
            act = planner.act(obs, mask, env)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        k = info["kpis"]
        ots.append(k["on_time_rate"])
        costs.append(k["energy_cost_inr"])
        forceds.append(k["forced_charges"])
        strands.append(k["strandings"])
        dts.append(info.get("decision_dt_mean_min", 0.0))

    return {
        "on_time_mean": round(float(np.mean(ots)), 4),
        "cost_mean_inr": round(float(np.mean(costs)), 2),
        "forced_mean": round(float(np.mean(forceds)), 3),
        "strandings_sum": int(np.sum(strands)),
        "dt_decision_mean_min": round(float(np.mean(dts)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("runs/ablations"))
    parser.add_argument("--eval-seeds", type=int, default=40)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs: List[Dict[str, Any]] = [
        {"name": "base_mlp_event", "train_kw": {}, "env_overrides": {}},
        {"name": "fixed_tick_3m", "train_kw": {"decision_tick_minutes": 3.0}, "env_overrides": {"decision_tick_minutes": 3.0}},
        {"name": "time_scaled_gamma", "train_kw": {"time_scale_gamma_per_min": 0.995}, "env_overrides": {"time_scale_gamma_per_min": 0.995}},
        {"name": "deepsets_encoder", "train_kw": {"use_deepsets": True}, "env_overrides": {}},
        {"name": "no_split_actions", "train_kw": {"allow_split": False}, "env_overrides": {"allow_split_actions": False}},
        {"name": "no_ctd_actions", "train_kw": {"allow_ctd": False}, "env_overrides": {"allow_ctd_actions": False}},
        {"name": "extended_obs", "train_kw": {"extended_obs": True}, "env_overrides": {"obs_mode": "v2_extended"}},
    ]

    rows: List[Dict[str, Any]] = []
    for sp in specs:
        rdir = args.out_dir / sp["name"]
        train(
            config_path="configs/nagpur.yaml",
            stages_path="configs/train_ablation.yaml",
            data_dir="data/nagpur",
            run_dir=rdir,
            seed=42,
            n_envs_override=1,
            warm_start_bc=True,
            **sp["train_kw"],
        )
        metrics = eval_checkpoint(
            rdir / "best_model.zip",
            rdir / "best_vecnormalize.pkl",
            sp["env_overrides"],
            num_seeds=args.eval_seeds,
        )
        rows.append({"ablation": sp["name"], **metrics})

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "ablation_summary.csv", index=False)
    lines = [
        f"# Controlled RL Ablations ({args.eval_seeds} held-out seeds across 6 presets, 30k matched steps)\n",
        "| Ablation | On-Time % | Cost INR | Forced | Strandings | Mean Decision dt (min) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['ablation']}` | {r['on_time_mean']*100:.2f}% | {r['cost_mean_inr']:.1f} | "
            f"{r['forced_mean']:.2f} | {r['strandings_sum']} | {r['dt_decision_mean_min']:.2f} |"
        )
    (args.out_dir / "ablation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
