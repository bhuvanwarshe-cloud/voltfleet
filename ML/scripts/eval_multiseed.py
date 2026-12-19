"""Evaluate 3 independent PPO training seeds (42, 43, 44) on identical held-out scenarios and report mean +/- std."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from scripts.evaluate import run_policy_on_scenario
from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.ppo_policy import PPOPlanner
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator


def main() -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)
    presets = list(cfg.presets.keys())
    num_seeds = 60
    start_seed = 20000

    out_dir = Path("runs/eval_multiseed")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = [Path("runs/ppo_v6_s42"), Path("runs/ppo_v6_s43"), Path("runs/ppo_v6_s44")]
    planners = {
        rd.name: PPOPlanner(rd / "best_model.zip", vecnorm_path=rd / "best_vecnormalize.pkl", deterministic=True)
        for rd in run_dirs
    }
    baselines = {
        "nearest": NearestPlanner(),
        "heuristic": HeuristicPlanner(),
        "rolling_horizon": RollingHorizonPlanner(oracle=False),
    }

    rows: List[Dict[str, float | str | int]] = []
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
        for rname, pl in planners.items():
            k, _ = run_policy_on_scenario("ppo", pl, scen, cfg, geo)
            rows.append(
                {
                    "seed": seed,
                    "preset": presets[i % len(presets)],
                    "model": rname,
                    "on_time_rate": k["on_time_rate"],
                    "energy_cost_inr": k["energy_cost_inr"],
                    "forced_charges": k["forced_charges"],
                    "strandings": k["strandings"],
                    "masked_action_hit_rate": k.get("masked_action_hit_rate", 0.0),
                }
            )
        for bname, pl in baselines.items():
            k, _ = run_policy_on_scenario(bname, pl, scen, cfg, geo)
            rows.append(
                {
                    "seed": seed,
                    "preset": presets[i % len(presets)],
                    "model": bname,
                    "on_time_rate": k["on_time_rate"],
                    "energy_cost_inr": k["energy_cost_inr"],
                    "forced_charges": k["forced_charges"],
                    "strandings": k["strandings"],
                    "masked_action_hit_rate": 0.0,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "multiseed_episodes.csv", index=False)

    per_model = df.groupby("model", as_index=False).agg(
        on_time=("on_time_rate", "mean"),
        cost_inr=("energy_cost_inr", "mean"),
        forced=("forced_charges", "mean"),
        strandings=("strandings", "sum"),
        mask_hit=("masked_action_hit_rate", "mean"),
    )
    ppo_only = per_model[per_model["model"].str.startswith("ppo_v6_")]

    lines = [
        f"# Multi-Seed PPO & Baseline Comparison ({num_seeds} held-out seeds across 6 presets)\n",
        "| Model | On-Time % | Cost INR | Forced | Strandings | MaskHit% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in per_model.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['on_time']*100:.2f}% | {r['cost_inr']:.1f} | "
            f"{r['forced']:.3f} | {int(r['strandings'])} | {r['mask_hit']*100:.1f}% |"
        )
    lines.append("")
    lines.append(
        f"**PPO 3-Seed Spread (`s42`, `s43`, `s44`):** On-Time = "
        f"{ppo_only['on_time'].mean()*100:.2f}% ± {ppo_only['on_time'].std(ddof=1)*100:.2f}%, "
        f"Cost = INR {ppo_only['cost_inr'].mean():.1f} ± {ppo_only['cost_inr'].std(ddof=1):.1f}, "
        f"Total Strandings = {int(ppo_only['strandings'].sum())}"
    )
    (out_dir / "multiseed_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
