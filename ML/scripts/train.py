"""Train MaskablePPO agent with curriculum stages, VecNormalize, and TensorBoard logging."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.sim.config import load_config
from voltfleet.sim.geo import NagpurGeo


def mask_fn(env: FleetEnv) -> np.ndarray:
    return env.action_masks()


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """Linear learning rate schedule from initial_value (progress=1) to final_value (progress=0)."""

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def make_env_fn(
    config_path: str,
    data_dir: str,
    seed: int,
    seed_range: Tuple[int, int],
    num_vans_range: Tuple[int, int],
    num_jobs_range: Tuple[int, int],
    num_chargers: int,
    traffic_variation: bool,
    disruption_prob: float,
) -> Callable[[], ActionMasker]:
    def _init() -> ActionMasker:
        env = FleetEnv(
            config_path=config_path,
            data_dir=data_dir,
            seed_range=seed_range,
            num_vans_range=num_vans_range,
            num_jobs_range=num_jobs_range,
            num_chargers=num_chargers,
            traffic_variation=traffic_variation,
            disruption_prob=disruption_prob,
        )
        env.reset(seed=seed)
        mon = Monitor(env)
        return ActionMasker(mon, lambda e: e.unwrapped.action_masks())

    return _init


class VoltFleetEvalCallback(BaseCallback):
    """Evaluates policy on held-out validation seeds and saves best by raw KPI composite."""

    def __init__(
        self,
        eval_env: FleetEnv,
        vec_env: VecNormalize,
        save_dir: Path,
        eval_freq: int = 25000,
        val_seeds: Optional[List[int]] = None,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.vec_env = vec_env
        self.save_dir = save_dir
        self.eval_freq = eval_freq
        self.val_seeds = val_seeds or list(range(10000, 10020))
        self.best_composite = -float("inf")
        self._last_eval = 0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval) < self.eval_freq:
            return True
        self._last_eval = self.num_timesteps

        obs_rms = self.vec_env.obs_rms
        clip_obs = getattr(self.vec_env, "clip_obs", 10.0)

        kpis_list: List[Dict[str, float]] = []
        rc_list: List[Dict[str, float]] = []
        ep_returns: List[float] = []
        for s in self.val_seeds:
            obs, _ = self.eval_env.reset(seed=s)
            done = False
            ep_ret = 0.0
            while not done:
                norm_obs = np.clip(
                    (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -clip_obs, clip_obs
                ).astype(np.float32)
                mask = self.eval_env.action_masks()
                action, _ = self.model.predict(norm_obs, action_masks=mask, deterministic=True)
                obs, r, term, trunc, info = self.eval_env.step(int(action))
                ep_ret += r
                done = term or trunc
            ep_returns.append(ep_ret)
            kpis_list.append(info["kpis"])
            if "reward_components" in info:
                rc_list.append(info["reward_components"])

        mean_ot = float(np.mean([k["on_time_rate"] for k in kpis_list]))
        mean_cost = float(np.mean([k["energy_cost_inr"] for k in kpis_list]))
        mean_q = float(np.mean([k["charger_queue_minutes"] for k in kpis_list]))
        mean_stress = float(np.mean([k["battery_stress_score"] for k in kpis_list]))
        mean_forced = float(np.mean([k["forced_charges"] for k in kpis_list]))
        total_strand = float(np.sum([k["strandings"] for k in kpis_list]))
        mean_ret = float(np.mean(ep_returns))

        # Composite KPI: on_time_rate - normalized_cost, hard constraint 0 strandings
        composite = mean_ot - (mean_cost / 5000.0) if total_strand == 0.0 else -999.0

        self.logger.record("eval/mean_return", mean_ret)
        self.logger.record("eval/on_time_rate", mean_ot)
        self.logger.record("eval/energy_cost_inr", mean_cost)
        self.logger.record("eval/queue_minutes", mean_q)
        self.logger.record("eval/battery_stress", mean_stress)
        self.logger.record("eval/forced_charges", mean_forced)
        self.logger.record("eval/strandings", total_strand)
        self.logger.record("eval/composite_kpi", composite)
        if rc_list:
            for rkey in rc_list[0]:
                self.logger.record(f"reward/{rkey}", float(np.mean([rc[rkey] for rc in rc_list])))

        if composite > self.best_composite:
            self.best_composite = composite
            self.model.save(self.save_dir / "best_model.zip")
            self.vec_env.save(str(self.save_dir / "best_vecnormalize.pkl"))
            if self.verbose:
                print(
                    f"[Eval @ {self.num_timesteps}] New best composite={composite:.4f} "
                    f"(on_time={mean_ot*100:.1f}%, cost={mean_cost:.1f} INR, strand={total_strand:.0f})"
                )
        return True


def _save_run_metadata(run_dir: Path, cfg_path: str, stages_path: str, seed: int) -> None:
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_hash = "unknown"

    meta = {
        "timestamp": datetime.now().isoformat(),
        "seed": seed,
        "python": sys.version,
        "platform": platform.platform(),
        "git_hash": git_hash,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with Path(cfg_path).open("r", encoding="utf-8") as src, (run_dir / "nagpur.yaml").open("w", encoding="utf-8") as dst:
        dst.write(src.read())
    with Path(stages_path).open("r", encoding="utf-8") as src, (run_dir / "train_stages.yaml").open("w", encoding="utf-8") as dst:
        dst.write(src.read())


def train(
    config_path: str = "configs/nagpur.yaml",
    stages_path: str = "configs/train_stages.yaml",
    data_dir: str = "data/nagpur",
    run_dir: Optional[Path] = None,
    seed: int = 42,
    quick: bool = False,
    resume_model: Optional[Path] = None,
    resume_vecnorm: Optional[Path] = None,
    n_envs_override: Optional[int] = None,
    max_stages: Optional[int] = None,
) -> Path:
    np.random.seed(seed)
    torch.manual_seed(seed)

    with Path(stages_path).open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    ppo_cfg = train_cfg["ppo"]

    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("runs") / f"{'quick_' if quick else 'ppo_'}{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_run_metadata(run_dir, config_path, stages_path, seed)

    stages = [train_cfg["quick"]] if quick else train_cfg["stages"]
    if max_stages is not None:
        stages = stages[:max_stages]

    n_envs = n_envs_override or int(ppo_cfg["n_envs"])
    cfg = load_config(config_path)
    geo = NagpurGeo(data_dir)

    model: Optional[MaskablePPO] = None
    vec_env: Optional[VecNormalize] = None
    total_steps_trained = 0
    t_start = time.perf_counter()

    for s_idx, stage in enumerate(stages):
        stage_name = stage["name"]
        timesteps = int(stage["timesteps"])
        print(f"\n=== Stage {s_idx + 1}/{len(stages)}: {stage_name} ({timesteps} steps, {n_envs} envs) ===")

        env_fns = [
            make_env_fn(
                config_path=config_path,
                data_dir=data_dir,
                seed=seed + i + s_idx * 100,
                seed_range=(0, 9999),
                num_vans_range=tuple(stage["num_vans_range"]),
                num_jobs_range=tuple(stage["num_jobs_range"]),
                num_chargers=int(stage["num_chargers"]),
                traffic_variation=bool(stage["traffic_variation"]),
                disruption_prob=float(stage["disruption_prob"]),
            )
            for i in range(n_envs)
        ]
        raw_vec = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

        if vec_env is not None:
            # Reuse VecNormalize running stats across curriculum stages
            prev_obs_rms = vec_env.obs_rms
            prev_ret_rms = vec_env.ret_rms
            vec_env.close()
            vec_env = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)
            vec_env.obs_rms = prev_obs_rms
            vec_env.ret_rms = prev_ret_rms
        elif resume_vecnorm is not None and resume_vecnorm.exists():
            vec_env = VecNormalize.load(str(resume_vecnorm), raw_vec)
            vec_env.training = True
            vec_env.norm_reward = True
        else:
            vec_env = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

        if model is None:
            if resume_model is not None and resume_model.exists():
                print(f"Resuming model from {resume_model}")
                model = MaskablePPO.load(str(resume_model), env=vec_env, device="cpu")
            else:
                model = MaskablePPO(
                    "MlpPolicy",
                    vec_env,
                    n_steps=int(ppo_cfg["n_steps"]),
                    batch_size=int(ppo_cfg["batch_size"]),
                    n_epochs=int(ppo_cfg["n_epochs"]),
                    gamma=float(ppo_cfg["gamma"]),
                    gae_lambda=float(ppo_cfg["gae_lambda"]),
                    clip_range=float(ppo_cfg["clip_range"]),
                    ent_coef=float(ppo_cfg["ent_coef"]),
                    learning_rate=linear_schedule(float(ppo_cfg["lr_start"]), float(ppo_cfg["lr_end"])),
                    vf_coef=float(ppo_cfg["vf_coef"]),
                    max_grad_norm=float(ppo_cfg["max_grad_norm"]),
                    target_kl=float(ppo_cfg["target_kl"]),
                    policy_kwargs={
                        "net_arch": dict(
                            pi=list(ppo_cfg["net_arch_pi"]),
                            vf=list(ppo_cfg["net_arch_vf"]),
                        ),
                        "activation_fn": torch.nn.Tanh,
                    },
                    tensorboard_log=str(run_dir / "tb"),
                    seed=seed,
                    verbose=1,
                    device="cpu",
                )
        else:
            model.set_env(vec_env)

        # Evaluate on full-range validation seeds in the final stage; stage-specific in earlier stages
        eval_env = FleetEnv(
            cfg=cfg,
            geo=geo,
            seed_range=(10000, 10099),
            num_vans_range=tuple(stage["num_vans_range"]),
            num_jobs_range=tuple(stage["num_jobs_range"]),
            num_chargers=int(stage["num_chargers"]),
            traffic_variation=bool(stage["traffic_variation"]),
            disruption_prob=float(stage["disruption_prob"]),
        )
        eval_cb = VoltFleetEvalCallback(
            eval_env=eval_env,
            vec_env=vec_env,
            save_dir=run_dir,
            eval_freq=min(int(ppo_cfg["eval_freq"]), max(5000, timesteps // 3)),
            val_seeds=list(range(10000, 10000 + int(ppo_cfg["n_eval_episodes"]))),
        )
        # Reset best_composite each stage so best_model.zip reflects the latest curriculum stage
        eval_cb.best_composite = -float("inf")
        ckpt_cb = CheckpointCallback(
            save_freq=max(10000, timesteps // (2 * n_envs)),
            save_path=str(run_dir / "checkpoints"),
            name_prefix=stage_name,
        )

        model.learn(
            total_timesteps=timesteps,
            callback=[eval_cb, ckpt_cb],
            reset_num_timesteps=(s_idx == 0 and resume_model is None),
            tb_log_name=stage_name,
        )
        total_steps_trained += timesteps

        # Save stage-end checkpoint
        model.save(run_dir / f"{stage_name}_final.zip")
        vec_env.save(str(run_dir / f"{stage_name}_vecnormalize.pkl"))

    if model is not None and vec_env is not None:
        model.save(run_dir / "final_model.zip")
        vec_env.save(str(run_dir / "final_vecnormalize.pkl"))
        # Ensure best_model exists even on very short runs
        if not (run_dir / "best_model.zip").exists():
            model.save(run_dir / "best_model.zip")
            vec_env.save(str(run_dir / "best_vecnormalize.pkl"))
        vec_env.close()

    wall = time.perf_counter() - t_start
    sps = total_steps_trained / max(wall, 1e-6)
    print(f"\n=== Training Complete ===")
    print(f"  Run dir: {run_dir}")
    print(f"  Total timesteps: {total_steps_trained}")
    print(f"  Wall time: {wall:.1f}s ({sps:.1f} steps/sec)")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MaskablePPO for VoltFleet.")
    parser.add_argument("--config", type=str, default="configs/nagpur.yaml")
    parser.add_argument("--stages", type=str, default="configs/train_stages.yaml")
    parser.add_argument("--data-dir", type=str, default="data/nagpur")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="50k-step smoke test on stage 1")
    parser.add_argument("--resume", type=Path, default=None, help="Path to model .zip to resume")
    parser.add_argument("--resume-vecnorm", type=Path, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--max-stages", type=int, default=None)
    args = parser.parse_args()

    train(
        config_path=args.config,
        stages_path=args.stages,
        data_dir=args.data_dir,
        run_dir=args.run_dir,
        seed=args.seed,
        quick=args.quick,
        resume_model=args.resume,
        resume_vecnorm=args.resume_vecnorm,
        n_envs_override=args.n_envs,
        max_stages=args.max_stages,
    )


if __name__ == "__main__":
    main()
