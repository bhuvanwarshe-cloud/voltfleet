"""Phase 5 tests: Reward v2 monotonicity, scarcity presets, mask freshness, and evaluation pipeline."""

from pathlib import Path

import numpy as np

from scripts.evaluate import evaluate
from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.sim.config import load_config


def test_reward_v2_monotonicity_and_failed_dominance() -> None:
    cfg = load_config("configs/nagpur.yaml")
    rw = cfg.reward
    assert rw.mode == "v2_inr"

    r_ontime = rw.delivery_value_inr
    r_1m = FleetEnv.late_delivery_reward_v2(1.0, rw)
    r_15m = FleetEnv.late_delivery_reward_v2(15.0, rw)
    r_60m = FleetEnv.late_delivery_reward_v2(60.0, rw)
    r_180m = FleetEnv.late_delivery_reward_v2(180.0, rw)

    # Strictly below on-time, negative, monotonically non-increasing (strictly decreasing before cap)
    assert r_ontime > r_1m > r_15m > r_60m >= r_180m
    assert r_1m < 0.0
    # Skipping a job (failed_job_penalty_inr) is strictly worse than any late delivery
    assert rw.failed_job_penalty_inr < r_180m
    # Always-wait worse than Nearest under Reward v2
    env = FleetEnv(cfg=cfg, seed_range=(20000, 20010))
    nearest = NearestPlanner()
    wait_rets, near_rets = [], []
    for s in range(20000, 20005):
        env.reset(seed=s)
        done, r_w = False, 0.0
        while not done:
            m = env.action_masks()
            act = env.wait_action_idx if m[env.wait_action_idx] else int(np.flatnonzero(m)[0])
            _, r, term, trunc, _ = env.step(act)
            r_w += r
            done = term or trunc
        wait_rets.append(r_w)

        obs, _ = env.reset(seed=s)
        done, r_n = False, 0.0
        while not done:
            m = env.action_masks()
            act = nearest.act(obs, m, env)
            obs, r, term, trunc, _ = env.step(act)
            r_n += r
            done = term or trunc
        near_rets.append(r_n)

    assert float(np.mean(wait_rets)) < float(np.mean(near_rets))


def test_mask_freshness_after_charger_outage() -> None:
    cfg = load_config("configs/nagpur.yaml")
    env = FleetEnv(cfg=cfg, seed_range=(0, 20))
    env.reset(seed=11)
    assert env.sim is not None
    # Mark all candidate chargers non-operational after _refresh_candidates()
    for ch in env.cand_chargers:
        if ch is not None:
            ch.operational = False
    mask = env.action_masks()
    base_ctd = env.k_jobs + 2 * env.m_chargers
    assert not np.any(mask[env.k_jobs : base_ctd])
    assert not np.any(mask[base_ctd : env.wait_action_idx])
    assert np.any(mask)


def test_scarcity_presets_and_evaluate_pipeline(tmp_path: Path) -> None:
    cfg = load_config("configs/nagpur.yaml")
    for name in ("easy", "balanced", "scarce_vans", "scarce_chargers", "disrupted", "stress"):
        assert name in cfg.presets

    out = evaluate(out_dir=tmp_path / "eval_out", num_seeds=6, start_seed=20000, preset_mode="scarcity")
    assert (out / "eval_episodes.csv").exists()
    assert (out / "eval_summary.csv").exists()
    assert (out / "eval_summary.md").exists()
    md = (out / "eval_summary.md").read_text(encoding="utf-8")
    assert "rolling_horizon" in md
    assert "Per-Preset" in md


def test_plan_execute_mismatch_and_env_ablations(tmp_path: Path) -> None:
    import torch
    from scripts.evaluate_uncertainty import run_uncertainty_sweep
    from voltfleet.rl.encoders import DeepSetsFleetExtractor

    # 1. Plan/execute mismatch under +-20% energy scale + stochastic traffic
    out_md = run_uncertainty_sweep(
        scales=[0.80, 1.00, 1.20],
        num_seeds=3,
        start_seed=20000,
        preset_name="balanced",
        model_path=None,
        out_dir=tmp_path / "unc_out",
    )
    assert out_md.exists()
    assert "Empirical Stranding Prob" in out_md.read_text(encoding="utf-8")

    # 2. Fixed decision ticks + continuous time-scale gamma + extended obs + ablations
    cfg = load_config("configs/nagpur.yaml")
    cfg.env = cfg.env.model_copy(
        update={
            "decision_tick_minutes": 5.0,
            "time_scale_gamma_per_min": 0.995,
            "allow_split_actions": False,
            "allow_ctd_actions": False,
            "obs_mode": "v2_extended",
        }
    )
    env = FleetEnv(cfg=cfg, seed_range=(20000, 20010))
    obs, _ = env.reset(seed=20001)
    assert obs.shape == (409 + 6 + env.k_jobs,)
    mask = env.action_masks()
    base_ctd = env.k_jobs + 2 * env.m_chargers
    assert not np.any(mask[base_ctd : env.wait_action_idx])
    assert not np.any(mask[env.wait_action_idx + 1 :])

    # DeepSets extractor forward pass check on extended or standard space
    ext = DeepSetsFleetExtractor(env.observation_space)
    out_t = ext(torch.as_tensor(obs).unsqueeze(0))
    assert out_t.shape == (1, 192)

