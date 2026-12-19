"""Evaluate PPO vs RollingHorizon vs baselines on held-out test seeds across difficulty presets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.ppo_policy import PPOPlanner
from voltfleet.planners.random_valid import RandomValidPlanner
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator

LEGACY_PRESETS = {
    "small": {"num_vans": 4, "num_jobs": 15, "num_chargers": 4, "disruption_prob": 0.10, "hard_case_prob": 0.20},
    "medium": {"num_vans": 8, "num_jobs": 40, "num_chargers": 7, "disruption_prob": 0.20, "hard_case_prob": 0.20},
    "large": {"num_vans": 12, "num_jobs": 70, "num_chargers": 9, "disruption_prob": 0.30, "hard_case_prob": 0.20},
}

KPI_COLS = [
    "total_energy_kwh",
    "kwh_per_delivery",
    "energy_cost_inr",
    "cost_per_delivery_inr",
    "on_time_rate",
    "mean_lateness_min",
    "unserved_jobs",
    "unserviceable_weight_jobs",
    "charger_queue_minutes",
    "plug_utilization",
    "peak_concurrent_charging_kw",
    "min_soc_reached",
    "mean_depth_of_discharge",
    "battery_stress_score",
    "forced_charges",
    "masked_action_hit_rate",
    "strandings",
    "fleet_driving_utilization",
]


def bootstrap_ci95(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> Tuple[float, float]:
    if len(values) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(values)
    for i in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_policy_on_scenario(
    policy_name: str,
    planner: Any,
    scen: Any,
    cfg: Any,
    geo: Any,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    if policy_name == "ppo":
        env = FleetEnv(cfg=cfg, geo=geo, fixed_scenario=scen)
        obs, _ = env.reset(seed=scen.seed, options={"scenario": scen})
        done = False
        total_steps = 0
        raw_masked_hits = 0
        while not done:
            mask = env.action_masks()
            nobs = planner.normalize_obs(obs)
            with torch.no_grad():
                dist = planner.model.policy.get_distribution(torch.as_tensor(nobs).unsqueeze(0))
                raw_act = int(torch.argmax(dist.distribution.logits, dim=-1).item())
            total_steps += 1
            if not mask[raw_act]:
                raw_masked_hits += 1
            act = planner.act(obs, mask, env)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        kpis = dict(info["kpis"])
        kpis["masked_action_hit_rate"] = round(raw_masked_hits / max(1, total_steps), 4)
        return kpis, env.render_log()

    sim = FleetSimulator(geo, cfg, scen)
    kpis = sim.run_episode(planner.decide_sim)
    kpis = dict(kpis)
    kpis["masked_action_hit_rate"] = 0.0
    return kpis, sim.event_log


def generate_plots(
    df: pd.DataFrame,
    out_dir: Path,
    example_logs: Dict[str, List[Dict[str, Any]]],
    cfg: Any,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    policies = [
        p
        for p in ["nearest", "heuristic", "rolling_horizon", "random_valid", "ppo"]
        if p in df["policy"].unique()
    ]
    metrics = [
        ("on_time_rate", "On-Time Rate (fraction)"),
        ("energy_cost_inr", "Energy Cost (INR)"),
        ("battery_stress_score", "Battery Stress Proxy"),
    ]
    colors = ["#4C78A8", "#F58518", "#72B7B2", "#999999", "#54A24B"]
    for ax, (col, title) in zip(axes, metrics):
        means, errs_low, errs_high = [], [], []
        for pol in policies:
            vals = df[df["policy"] == pol][col].to_numpy(dtype=np.float64)
            m = float(np.mean(vals))
            lo, hi = bootstrap_ci95(vals)
            means.append(m)
            errs_low.append(max(0.0, m - lo))
            errs_high.append(max(0.0, hi - m))
        x = np.arange(len(policies))
        ax.bar(x, means, yerr=[errs_low, errs_high], capsize=4, color=colors[: len(policies)])
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=20)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"VoltFleet Evaluation (geo_mode={cfg.city.source}, Simulated Data, 95% Bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_bar.png", dpi=150)
    plt.close(fig)

    ref_pol = "ppo" if "ppo" in example_logs else "rolling_horizon"
    if ref_pol in example_logs:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        van_points: Dict[str, List[Tuple[float, float]]] = {}
        for ev in example_logs[ref_pol]:
            if ev["van"] and ev["soc"] is not None:
                van_points.setdefault(ev["van"], []).append((ev["t"], ev["soc"]))
        for vid, pts in sorted(van_points.items())[:6]:
            pts.sort(key=lambda x: x[0])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=".", markersize=3, label=vid)
        ax.axhline(cfg.fleet.planning_reserve_frac * 100.0, color="red", linestyle="--", label="Planning Reserve")
        ax.set_xlabel("Minute of Day (0 = 06:00, 960 = 22:00)")
        ax.set_ylabel("SoC (%)")
        ax.set_title(f"Example Day Van SoC Trajectories ({ref_pol}, Simulated Data)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "soc_example_day.png", dpi=150)
        plt.close(fig)

        bins = np.zeros(16, dtype=np.float64)
        for ev in example_logs[ref_pol]:
            if ev["type"] == "charge_start":
                h = min(15, max(0, int(ev["t"] // 60)))
                bins[h] += ev["kwh"]
        fig, ax = plt.subplots(figsize=(9, 4))
        hours = [f"{6 + i:02d}:00" for i in range(16)]
        ax.bar(range(len(hours)), bins, color="#4C78A8")
        ax.set_xticks(range(len(hours)))
        ax.set_xticklabels(hours, rotation=45, ha="right")
        ax.set_ylabel("Energy Started Charging (kWh)")
        ax.set_title(f"Hourly Charging Demand ({ref_pol}, Simulated Data)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "charger_load.png", dpi=150)
        plt.close(fig)


def evaluate(
    model_path: Optional[Path] = None,
    vecnorm_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    num_seeds: int = 200,
    start_seed: int = 20000,
    preset_mode: str = "scarcity",
) -> Path:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)

    if out_dir is None:
        out_dir = model_path.parent if model_path is not None else Path("runs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ppo_planner = None
    if model_path is not None and model_path.exists():
        ppo_planner = PPOPlanner(model_path, vecnorm_path=vecnorm_path, deterministic=True)

    policies = ["nearest", "heuristic", "rolling_horizon", "random_valid"]
    if ppo_planner is not None:
        policies.append("ppo")

    if preset_mode == "legacy":
        preset_map = LEGACY_PRESETS
    else:
        preset_map = {k: v.model_dump() for k, v in cfg.presets.items()}

    rows: List[Dict[str, Any]] = []
    example_logs: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()

    preset_names = list(preset_map.keys())
    for i in range(num_seeds):
        seed = start_seed + i
        preset_name = preset_names[i % len(preset_names)]
        p_cfg = preset_map[preset_name]
        scen = gen.generate(
            seed=seed,
            num_vans=p_cfg["num_vans"],
            num_jobs=p_cfg["num_jobs"],
            num_chargers=p_cfg["num_chargers"],
            traffic_variation=True,
            disruption_prob=p_cfg["disruption_prob"],
            hard_case_prob=p_cfg.get("hard_case_prob", 0.20),
        )

        for pol in policies:
            if pol == "nearest":
                pl = NearestPlanner()
            elif pol == "heuristic":
                pl = HeuristicPlanner()
            elif pol == "rolling_horizon":
                pl = RollingHorizonPlanner(oracle=False)
            elif pol == "random_valid":
                pl = RandomValidPlanner(seed=seed)
            else:
                pl = ppo_planner

            kpis, log = run_policy_on_scenario(pol, pl, scen, cfg, geo)
            row = {"seed": seed, "preset": preset_name, "policy": pol}
            row.update(kpis)
            rows.append(row)
            if i == 1:
                example_logs[pol] = log

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "eval_episodes.csv", index=False)

    # Overall and per-preset summaries
    summary_rows: List[Dict[str, Any]] = []
    for scope_name, scope_df in [("ALL", df)] + [(pname, df[df["preset"] == pname]) for pname in preset_names]:
        for pol in policies:
            sub = scope_df[scope_df["policy"] == pol]
            if sub.empty:
                continue
            srow: Dict[str, Any] = {"preset": scope_name, "policy": pol, "n_episodes": len(sub)}
            for col in KPI_COLS:
                vals = sub[col].to_numpy(dtype=np.float64)
                lo, hi = bootstrap_ci95(vals)
                srow[f"{col}_mean"] = round(float(np.mean(vals)), 4)
                srow[f"{col}_std"] = round(float(np.std(vals)), 4)
                srow[f"{col}_ci95_lo"] = round(lo, 4)
                srow[f"{col}_ci95_hi"] = round(hi, 4)
            summary_rows.append(srow)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "eval_summary.csv", index=False)

    overall_rows = [sr for sr in summary_rows if sr["preset"] == "ALL"]
    md_lines = [
        "# VoltFleet Evaluation Summary (Simulated Data)",
        f"- **Geo mode**: `{geo.geo_mode}` (approximate_geography={geo.approximate_geography})",
        f"- **Held-out seeds**: `{start_seed}..{start_seed + num_seeds - 1}` ({num_seeds} episodes across {preset_names})",
        f"- **Elapsed**: {time.perf_counter() - t0:.1f}s\n",
        "## Overall Summary",
        "| Policy | On-Time % (95% CI) | Cost INR (95% CI) | INR/Del | Stress Proxy | Forced | MaskHit% | Strandings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in overall_rows:
        ot_str = f"{sr['on_time_rate_mean']*100:.2f}% [{sr['on_time_rate_ci95_lo']*100:.2f}, {sr['on_time_rate_ci95_hi']*100:.2f}]"
        c_str = f"{sr['energy_cost_inr_mean']:.1f} [{sr['energy_cost_inr_ci95_lo']:.1f}, {sr['energy_cost_inr_ci95_hi']:.1f}]"
        md_lines.append(
            f"| `{sr['policy']}` | {ot_str} | {c_str} | {sr['cost_per_delivery_inr_mean']:.2f} | "
            f"{sr['battery_stress_score_mean']:.2f} | {sr['forced_charges_mean']:.2f} | "
            f"{sr['masked_action_hit_rate_mean']*100:.1f}% | {sr['strandings_mean']*sr['n_episodes']:.0f} |"
        )

    md_lines.append("\n## Per-Preset On-Time % & Cost")
    md_lines.append("| Preset | Policy | N | On-Time % | Cost INR | Forced | Strandings |")
    md_lines.append("|---|---|---:|---:|---:|---:|---:|")
    for sr in summary_rows:
        if sr["preset"] == "ALL":
            continue
        md_lines.append(
            f"| `{sr['preset']}` | `{sr['policy']}` | {sr['n_episodes']} | {sr['on_time_rate_mean']*100:.2f}% | "
            f"{sr['energy_cost_inr_mean']:.1f} | {sr['forced_charges_mean']:.2f} | {sr['strandings_mean']*sr['n_episodes']:.0f} |"
        )

    if "ppo" in policies:
        piv_ot = df.pivot(index="seed", columns="policy", values="on_time_rate")
        piv_cost = df.pivot(index="seed", columns="policy", values="energy_cost_inr")
        md_lines.append("\n## Paired Per-Seed Comparison (PPO vs Baselines)")
        for base in ("rolling_horizon", "nearest", "heuristic"):
            if base not in piv_ot.columns:
                continue
            w = int((piv_ot["ppo"] > piv_ot[base]).sum())
            t = int((piv_ot["ppo"] == piv_ot[base]).sum())
            l = int((piv_ot["ppo"] < piv_ot[base]).sum())
            cw = int((piv_cost["ppo"] < piv_cost[base]).sum())
            md_lines.append(f"- **PPO vs {base}**: On-time W/T/L = {w}/{t}/{l}; lower cost on {cw}/{num_seeds} seeds.")

    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "eval_summary.md").write_text(md_text, encoding="utf-8")
    generate_plots(df, out_dir, example_logs, cfg)
    print(md_text)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoltFleet policies on held-out seeds.")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-seeds", type=int, default=200)
    parser.add_argument("--start-seed", type=int, default=20000)
    parser.add_argument("--preset-mode", choices=["scarcity", "legacy"], default="scarcity")
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        vecnorm_path=args.vecnorm,
        out_dir=args.out_dir,
        num_seeds=args.num_seeds,
        start_seed=args.start_seed,
        preset_mode=args.preset_mode,
    )


if __name__ == "__main__":
    main()
