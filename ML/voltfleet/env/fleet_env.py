"""Gymnasium environment wrapper with complete fleet-wide state, coordination actions, and reward logging."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from voltfleet.sim.charging import estimate_charge_minutes_and_cost, price_per_kwh
from voltfleet.sim.config import VoltFleetConfig, load_config
from voltfleet.sim.energy import leg_energy_kwh, leg_time_min
from voltfleet.sim.engine import ChargerState, FleetSimulator, JobState, VanState
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import Scenario, ScenarioGenerator


class FleetEnv(gym.Env):
    """Centralized fleet-wide Gymnasium environment with action masking.

    Observation (409 floats):
      - Active van block (10)
      - All-fleet vehicles block: 15 slots x 16 features (240)
      - Time, traffic, closures & incidents block (11)
      - Top K=8 pending jobs x 13 features (104)
      - Top M=4 nearest chargers x 9 features (36)
      - Global fleet summary (8)

    Action space Discrete(33):
      - 0..7:   Direct delivery for candidate job k
      - 8..11:  Quick charge (target 55% SoC) at candidate charger m
      - 12..15: Full charge (target 85% SoC) at candidate charger m
      - 16..23: Chained Charge-Then-Deliver plan (best charger -> exact needed SoC -> job k)
      - 24:     Defer / Wait
      - 25..32: Split divisible job k into two coordinated half-weight deliveries & take half
    """

    metadata = {"render_modes": ["ansi"]}

    VAN_TYPES = ("e-cargo-3w", "small-e-van", "e-van")
    MAX_FLEET_SLOTS = 15

    def __init__(
        self,
        cfg: Optional[VoltFleetConfig] = None,
        geo: Optional[NagpurGeo] = None,
        config_path: str = "configs/nagpur.yaml",
        data_dir: str = "data/nagpur",
        seed_range: Tuple[int, int] = (0, 9999),
        num_vans_range: Optional[Tuple[int, int]] = None,
        num_jobs_range: Optional[Tuple[int, int]] = None,
        num_chargers: Optional[int] = None,
        traffic_variation: bool = True,
        disruption_prob: float = 0.25,
        fixed_scenario: Optional[Scenario] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else load_config(config_path)
        self.geo = geo if geo is not None else NagpurGeo(data_dir)
        self.generator = ScenarioGenerator(self.geo, self.cfg)

        self.seed_range = seed_range
        self.num_vans_range = num_vans_range
        self.num_jobs_range = num_jobs_range
        self.num_chargers = num_chargers
        self.traffic_variation = traffic_variation
        self.disruption_prob = disruption_prob
        self.fixed_scenario = fixed_scenario

        self.k_jobs = self.cfg.env.k_jobs
        self.m_chargers = self.cfg.env.m_chargers

        self.obs_dim = (
            10 + (self.MAX_FLEET_SLOTS * 16) + 11 + (13 * self.k_jobs) + (9 * self.m_chargers) + 8
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.wait_action_idx = self.k_jobs + (2 * self.m_chargers) + self.k_jobs
        self.n_actions = self.wait_action_idx + 1 + self.k_jobs
        self.action_space = spaces.Discrete(self.n_actions)

        self.sim: Optional[FleetSimulator] = None
        self.cand_jobs: List[Optional[JobState]] = [None] * self.k_jobs
        self.cand_chargers: List[Optional[ChargerState]] = [None] * self.m_chargers
        self.cand_charge_then_job: List[Optional[Tuple[ChargerState, float]]] = [None] * self.k_jobs
        self._rng = np.random.default_rng(0)
        self._last_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._ep_reward_components: Dict[str, float] = {}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        scen: Optional[Scenario] = None
        if options and "scenario" in options:
            scen = options["scenario"]
        elif self.fixed_scenario is not None:
            scen = self.fixed_scenario
        else:
            scen_seed = (
                int(seed)
                if seed is not None
                else int(self._rng.integers(self.seed_range[0], self.seed_range[1] + 1))
            )
            sub_rng = np.random.default_rng(scen_seed)
            n_vans = (
                int(sub_rng.integers(self.num_vans_range[0], self.num_vans_range[1] + 1))
                if self.num_vans_range is not None
                else None
            )
            n_jobs = (
                int(sub_rng.integers(self.num_jobs_range[0], self.num_jobs_range[1] + 1))
                if self.num_jobs_range is not None
                else None
            )
            scen = self.generator.generate(
                seed=scen_seed,
                num_vans=n_vans,
                num_jobs=n_jobs,
                num_chargers=self.num_chargers,
                traffic_variation=self.traffic_variation,
                disruption_prob=self.disruption_prob,
            )

        self.sim = FleetSimulator(self.geo, self.cfg, scen)
        self._ep_reward_components = {
            "delivery": 0.0,
            "failed": 0.0,
            "energy_cost": 0.0,
            "energy_used": 0.0,
            "queue": 0.0,
            "idle_wait": 0.0,
            "stress": 0.0,
            "forced_charge": 0.0,
            "terminal": 0.0,
        }
        vid = self.sim.run_until_decision()
        if vid is None:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
            self._last_obs = obs
            return obs, {"kpis": self.sim.get_kpis(), "reward_components": dict(self._ep_reward_components)}

        self._refresh_candidates()
        obs = self._build_obs()
        self._last_obs = obs
        return obs, {}

    def _find_best_charge_then_job(self, van: VanState, job: JobState) -> Optional[Tuple[ChargerState, float]]:
        """Find best reachable charger + target SoC to complete job safely after charging."""
        assert self.sim is not None
        if job.status != "PENDING" or job.weight_kg > van.payload_kg:
            return None
        if van.soc >= 0.90:
            return None

        tf = self.sim.traffic.factor(self.sim.t, self.geo.zone(van.node_key))
        best_opt: Optional[Tuple[ChargerState, float]] = None
        best_total_t = float("inf")

        for ch in self.sim.operational_chargers():
            if not self.sim.is_charger_feasible(van, ch):
                continue
            d_vc = self.geo.dist(van.node_key, ch.node_key)
            t_vc = leg_time_min(self.geo.time(van.node_key, ch.node_key), tf)
            e_vc = leg_energy_kwh(d_vc, van.base_kwh_per_km, 0.0, tf, self.cfg.energy, van.consumption_scale)
            e_at_c = van.energy_kwh - e_vc

            tf_c = self.sim.traffic.factor(self.sim.t + t_vc, self.geo.zone(ch.node_key))
            e_cp = leg_energy_kwh(
                self.geo.dist(ch.node_key, job.pickup_key), van.base_kwh_per_km, 0.0, tf_c, self.cfg.energy, van.consumption_scale
            )
            e_pd = leg_energy_kwh(
                self.geo.dist(job.pickup_key, job.drop_key), van.base_kwh_per_km, job.weight_kg, tf_c, self.cfg.energy, van.consumption_scale
            )
            e_dc = self.sim.min_energy_to_nearest_working_charger(job.drop_key, van)
            reserve_kwh = self.cfg.fleet.safe_reserve_frac * van.usable_capacity_kwh
            needed_kwh = e_cp + e_pd + e_dc + reserve_kwh
            target_soc = min(0.95, max(0.50, (needed_kwh / max(van.usable_capacity_kwh, 1e-9)) + 0.03))
            if target_soc * van.usable_capacity_kwh < needed_kwh - 1e-6:
                continue

            best_plug = max(
                (pl for pl in ch.plugs if (pl.plug_type == "DC" and van.max_dc_kw > 0) or (pl.plug_type == "AC" and van.max_ac_kw > 0)),
                key=lambda pl: min(pl.power_kw, van.max_dc_kw if pl.plug_type == "DC" else van.max_ac_kw),
                default=None,
            )
            if best_plug is None:
                continue
            chg_min, _ = estimate_charge_minutes_and_cost(
                start_t_min=self.sim.t + t_vc,
                start_energy_kwh=e_at_c,
                usable_capacity_kwh=van.usable_capacity_kwh,
                target_soc=target_soc,
                plug_kw=best_plug.power_kw,
                plug_type=best_plug.plug_type,
                van_max_ac_kw=van.max_ac_kw,
                van_max_dc_kw=van.max_dc_kw,
                tariff=self.cfg.tariff,
                charging_cfg=self.cfg.charging,
                stress_cfg=self.cfg.stress,
            )
            q_wait = 0.0 if ch.free_plugs_for(van) else (len(ch.queue) + 1) * 15.0 / max(1, len(ch.plugs))
            t_cp = leg_time_min(self.geo.time(ch.node_key, job.pickup_key), tf_c)
            t_pd = leg_time_min(self.geo.time(job.pickup_key, job.drop_key), tf_c)
            total_t = t_vc + q_wait + chg_min + t_cp + t_pd
            if total_t < best_total_t:
                best_total_t = total_t
                best_opt = (ch, round(target_soc, 3))
        return best_opt

    def _refresh_candidates(self) -> None:
        assert self.sim is not None
        vid = self.sim.pending_decision_van_id
        if vid is None:
            self.cand_jobs = [None] * self.k_jobs
            self.cand_chargers = [None] * self.m_chargers
            self.cand_charge_then_job = [None] * self.k_jobs
            return

        van = self.sim.vans[vid]
        tf = self.sim.traffic.factor(self.sim.t, self.geo.zone(van.node_key))

        pending = self.sim.pending_jobs()
        scored_jobs: List[Tuple[float, float, JobState]] = []
        for j in pending:
            t1 = leg_time_min(self.geo.time(van.node_key, j.pickup_key), tf)
            t2 = leg_time_min(self.geo.time(j.pickup_key, j.drop_key), tf)
            est_finish = self.sim.t + t1 + self.cfg.operating_day.pickup_load_min + t2 + j.service_time
            slack = j.deadline - est_finish
            scored_jobs.append((slack, t1 + t2, j))

        # Mix urgent (least slack) + efficient (nearest travel time) so PPO sees nearby quick jobs too
        by_slack = sorted(scored_jobs, key=lambda x: (x[0], x[1]))
        by_dist = sorted(scored_jobs, key=lambda x: (x[1], x[0]))
        half_k = self.k_jobs // 2
        chosen: List[JobState] = []
        seen_ids = set()
        for _, _, j in by_slack[:half_k]:
            chosen.append(j)
            seen_ids.add(j.id)
        for _, _, j in by_dist:
            if len(chosen) >= self.k_jobs:
                break
            if j.id not in seen_ids:
                chosen.append(j)
                seen_ids.add(j.id)
        for _, _, j in by_slack:
            if len(chosen) >= self.k_jobs:
                break
            if j.id not in seen_ids:
                chosen.append(j)
                seen_ids.add(j.id)
        self.cand_jobs = [chosen[i] if i < len(chosen) else None for i in range(self.k_jobs)]

        op_chargers = self.sim.operational_chargers()
        op_chargers.sort(key=lambda c: self.geo.time(van.node_key, c.node_key))
        self.cand_chargers = [op_chargers[i] if i < len(op_chargers) else None for i in range(self.m_chargers)]

        self.cand_charge_then_job = [
            self._find_best_charge_then_job(van, job) if job is not None else None
            for job in self.cand_jobs
        ]

    def _is_half_split_feasible(self, van: VanState, job: JobState) -> bool:
        assert self.sim is not None
        if not job.divisible or job.status != "PENDING":
            return False
        half_w = round(job.weight_kg * 0.5, 1)
        if half_w > van.payload_kg:
            return False
        tmp_job = JobState(
            id=job.id,
            pickup_key=job.pickup_key,
            drop_key=job.drop_key,
            weight_kg=half_w,
            release_time=job.release_time,
            deadline=job.deadline,
            service_time=job.service_time,
            priority=job.priority,
            status="PENDING",
        )
        return self.sim.is_job_feasible(van, tmp_job, check_deadline=self.cfg.env.hard_deadline)

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        if self.sim is None or self.sim.done or self.sim.pending_decision_van_id is None:
            mask[self.wait_action_idx] = True
            return mask

        van = self.sim.vans[self.sim.pending_decision_van_id]
        # 0..K-1: direct job
        for idx, job in enumerate(self.cand_jobs):
            if job is not None and self.sim.is_job_feasible(
                van, job, check_deadline=self.cfg.env.hard_deadline
            ):
                mask[idx] = True

        # K..K+M-1 (55%) and K+M..K+2M-1 (85%) — avoid pointless top-ups when SoC >= 65%
        has_any_direct = bool(np.any(mask[: self.k_jobs]))
        for idx, ch in enumerate(self.cand_chargers):
            if ch is not None and self.sim.is_charger_feasible(van, ch):
                if van.soc < 0.50:
                    mask[self.k_jobs + idx] = True
                if van.soc < 0.65 or (not has_any_direct and van.soc < 0.80):
                    mask[self.k_jobs + self.m_chargers + idx] = True

        # K+2M..2K+2M-1: charge-then-deliver (only when direct job idx is NOT feasible due to energy)
        base_ctd = self.k_jobs + 2 * self.m_chargers
        for idx, opt in enumerate(self.cand_charge_then_job):
            if opt is not None and not mask[idx]:
                mask[base_ctd + idx] = True

        # 25..32: split divisible job & take half
        base_split = self.wait_action_idx + 1
        for idx, job in enumerate(self.cand_jobs):
            if job is not None and self._is_half_split_feasible(van, job):
                mask[base_split + idx] = True

        has_direct_job = bool(np.any(mask[: self.k_jobs])) or bool(np.any(mask[base_split:]))
        has_other = bool(np.any(mask[: self.wait_action_idx])) or bool(np.any(mask[base_split:]))
        if not has_other or not has_direct_job or van.consecutive_waits < self.cfg.env.max_consecutive_waits:
            mask[self.wait_action_idx] = True
        return mask

    def _build_obs(self) -> np.ndarray:
        assert self.sim is not None
        vid = self.sim.pending_decision_van_id
        if vid is None:
            return np.zeros(self.obs_dim, dtype=np.float32)

        van = self.sim.vans[vid]
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        p = 0

        # 1. Active Van block (10)
        nx, ny = self.geo.norm_coords(van.node_key)
        obs[p] = np.clip(van.soc, 0.0, 1.0)
        obs[p + 1] = van.health
        obs[p + 2] = van.usable_capacity_kwh / 40.0
        obs[p + 3] = nx
        obs[p + 4] = ny
        obs[p + 5] = van.payload_kg / 1000.0
        for ti, tname in enumerate(self.VAN_TYPES):
            obs[p + 6 + ti] = 1.0 if van.van_type == tname else 0.0
        obs[p + 9] = min(1.0, max(0.0, (self.sim.t - van.time_free) / 60.0))
        p += 10

        # 2. All-fleet vehicles block (15 * 16 = 240)
        van_predictions: List[Tuple[VanState, float, int, float]] = []
        for idx in range(self.MAX_FLEET_SLOTS):
            if idx < len(self.sim.van_order):
                ov = self.sim.vans[self.sim.van_order[idx]]
                free_t, end_node, end_soc = self.sim.predict_van_availability(ov)
                van_predictions.append((ov, free_t, end_node, end_soc))
                ex, ey = self.geo.norm_coords(end_node)
                avail_payload = max(0.0, ov.payload_kg - ov.current_payload_kg)
                obs[p] = 1.0
                obs[p + 1] = 1.0 if ov.id == van.id else 0.0
                obs[p + 2] = 1.0 if ov.state in ("IDLE", "WAITING") else 0.0
                obs[p + 3] = 1.0 if ov.state in ("CHARGING", "QUEUED", "TO_CHARGER") else 0.0
                obs[p + 4] = 1.0 if ov.state == "BROKEN" else 0.0
                obs[p + 5] = np.clip(ov.soc, 0.0, 1.0)
                obs[p + 6] = ov.usable_capacity_kwh / 40.0
                obs[p + 7] = ov.payload_kg / 1000.0
                obs[p + 8] = ov.current_payload_kg / 1000.0
                obs[p + 9] = avail_payload / 1000.0
                obs[p + 10] = min(2.0, ov.leg_travelled_km / 25.0)
                obs[p + 11] = min(2.0, ov.leg_remaining_km / 25.0)
                obs[p + 12] = min(2.0, max(0.0, (free_t - self.sim.t) / 120.0))
                obs[p + 13] = np.clip(end_soc, 0.0, 1.0)
                obs[p + 14] = ex
                obs[p + 15] = ey
            p += 16

        # 3. Time, traffic, closures & incidents block (11)
        day_len = max(self.sim.day_end, 1.0)
        angle = 2.0 * math.pi * (self.sim.t / day_len)
        tf_now = self.sim.traffic.factor(self.sim.t, self.geo.zone(van.node_key))
        obs[p] = math.sin(angle)
        obs[p + 1] = math.cos(angle)
        obs[p + 2] = np.clip(self.sim.t / day_len, 0.0, 1.0)
        obs[p + 3] = price_per_kwh(self.sim.t, "AC", self.cfg.tariff) / 12.0
        obs[p + 4] = tf_now / 2.5
        for z in range(3):
            obs[p + 5 + z] = 1.0 if self.sim.traffic.has_closure(self.sim.t, z) else 0.0
            obs[p + 8 + z] = 1.0 if self.sim.traffic.has_incident(self.sim.t, z) else 0.0
        p += 11

        # 4. Jobs block (13 * K = 104)
        hub_map = {hk: idx for idx, hk in enumerate(self.geo.hub_keys)}
        for job in self.cand_jobs:
            if job is not None:
                d1 = self.geo.dist(van.node_key, job.pickup_key)
                t1 = leg_time_min(self.geo.time(van.node_key, job.pickup_key), tf_now)
                e1 = leg_energy_kwh(d1, van.base_kwh_per_km, 0.0, tf_now, self.cfg.energy, van.consumption_scale)

                tf_drop = self.sim.traffic.factor(
                    self.sim.t + t1 + self.cfg.operating_day.pickup_load_min,
                    self.geo.zone(job.pickup_key),
                )
                d2 = self.geo.dist(job.pickup_key, job.drop_key)
                t2 = leg_time_min(self.geo.time(job.pickup_key, job.drop_key), tf_drop)
                e2 = leg_energy_kwh(
                    d2, van.base_kwh_per_km, job.weight_kg, tf_drop, self.cfg.energy, van.consumption_scale
                )

                total_e = e1 + e2
                soc_after = (van.energy_kwh - total_e) / max(van.usable_capacity_kwh, 1e-9)
                finish_t = self.sim.t + t1 + self.cfg.operating_day.pickup_load_min + t2 + job.service_time
                slack = job.deadline - finish_t

                best_other_t = finish_t
                for ov, free_t, end_node, _ in van_predictions:
                    if ov.id != van.id and ov.state != "BROKEN" and ov.payload_kg >= job.weight_kg:
                        ot1 = self.geo.time(end_node, job.pickup_key)
                        best_other_t = min(best_other_t, free_t + ot1 + t2)

                obs[p] = 1.0
                obs[p + 1] = min(2.0, t1 / 60.0)
                obs[p + 2] = min(2.0, t2 / 60.0)
                obs[p + 3] = min(2.0, total_e / max(van.usable_capacity_kwh, 1e-9))
                obs[p + 4] = np.clip(soc_after, -1.0, 1.0)
                obs[p + 5] = np.clip(slack / 180.0, -1.0, 1.0)
                obs[p + 6] = min(2.0, job.weight_kg / max(van.payload_kg, 1.0))
                obs[p + 7] = 1.0 if job.priority == "urgent" else 0.0
                obs[p + 8] = 1.0 if job.divisible else 0.0
                h_idx = hub_map.get(job.pickup_key, 0)
                if 0 <= h_idx < 3:
                    obs[p + 9 + h_idx] = 1.0
                obs[p + 12] = np.clip((best_other_t - finish_t) / 60.0, -1.0, 1.0)
            p += 13

        # 5. Chargers block (9 * M = 36)
        for ch in self.cand_chargers:
            if ch is not None:
                d_c = self.geo.dist(van.node_key, ch.node_key)
                t_c = leg_time_min(self.geo.time(van.node_key, ch.node_key), tf_now)
                e_c = leg_energy_kwh(d_c, van.base_kwh_per_km, 0.0, tf_now, self.cfg.energy, van.consumption_scale)
                soc_arr = (van.energy_kwh - e_c) / max(van.usable_capacity_kwh, 1e-9)
                free_p = len(ch.free_plugs_for(van))
                total_p = max(1, len(ch.plugs))
                q_len = len(ch.queue)
                est_wait = 0.0 if free_p > 0 else (q_len + 1) * 15.0 / total_p
                max_eff_kw = max(
                    (
                        min(pl.power_kw, van.max_dc_kw if pl.plug_type == "DC" else van.max_ac_kw)
                        for pl in ch.plugs
                    ),
                    default=0.0,
                )
                has_dc = any(pl.plug_type == "DC" for pl in ch.plugs)
                p_now = price_per_kwh(self.sim.t + t_c, "DC" if has_dc else "AC", self.cfg.tariff)

                obs[p] = 1.0
                obs[p + 1] = min(2.0, t_c / 60.0)
                obs[p + 2] = np.clip(soc_arr, -1.0, 1.0)
                obs[p + 3] = free_p / total_p
                obs[p + 4] = min(2.0, q_len / 5.0)
                obs[p + 5] = min(2.0, est_wait / 60.0)
                obs[p + 6] = min(1.0, max_eff_kw / 60.0)
                obs[p + 7] = p_now / 12.0
                obs[p + 8] = 1.0 if has_dc else 0.0
            p += 9

        # 6. Global block (8)
        active_jobs = [j for j in self.sim.jobs.values() if j.status != "SPLIT"]
        n_pending = sum(1 for j in active_jobs if j.status == "PENDING")
        n_done = sum(1 for j in active_jobs if j.status in ("DONE", "LATE_DONE"))
        n_idle = sum(1 for v in self.sim.vans.values() if v.state in ("IDLE", "WAITING"))
        n_busy = len(self.sim.vans) - n_idle
        mean_soc = float(np.mean([v.soc for v in self.sim.vans.values()])) if self.sim.vans else 0.0
        total_plugs = sum(len(c.plugs) for c in self.sim.chargers.values())
        busy_plugs = sum(1 for c in self.sim.chargers.values() for pl in c.plugs if pl.occupied_by is not None)
        total_cost = sum(v.cost_inr for v in self.sim.vans.values())
        n_vans = max(1, len(self.sim.vans))
        obs[p] = min(2.0, n_pending / 50.0)
        obs[p + 1] = n_done / max(1, len(active_jobs))
        obs[p + 2] = n_idle / n_vans
        obs[p + 3] = n_busy / n_vans
        obs[p + 4] = mean_soc
        obs[p + 5] = busy_plugs / max(1, total_plugs)
        obs[p + 6] = min(2.0, total_cost / 5000.0)
        obs[p + 7] = np.clip((day_len - self.sim.t) / day_len, 0.0, 1.0)

        return obs

    def _compute_reward(self, deltas: Dict[str, Any], terminated: bool) -> float:
        assert self.sim is not None
        rw = self.cfg.reward

        deliv = deltas["on_time_deliveries"] * rw.on_time_delivery + deltas["urgent_on_time"] * rw.urgent_on_time_bonus
        for lateness in deltas["late_lateness_list"]:
            deliv += max(rw.late_floor, rw.late_delivery_base - rw.late_per_minute * lateness)

        failed = deltas["failed_jobs"] * rw.failed_job_penalty
        e_cost = deltas["energy_cost_inr"] * rw.energy_cost_per_inr + deltas["peak_unneeded_charges"] * rw.peak_unneeded_charge_penalty
        e_used = deltas["energy_used_kwh"] * rw.energy_used_per_kwh
        queue = deltas["queue_minutes"] * rw.queue_per_minute
        idle_wait = deltas["idle_wait_minutes"] * rw.idle_wait_per_minute
        stress = deltas["stress_added"] * rw.stress_per_unit
        forced = deltas["forced_charges"] * rw.forced_charge_penalty + deltas["strandings"] * rw.stranding_penalty

        term_r = 0.0
        if terminated and self.sim.vans:
            mean_soc_pct = float(np.mean([v.soc for v in self.sim.vans.values()])) * 100.0
            if mean_soc_pct > 50.0:
                term_r = min(rw.terminal_soc_bonus_max, rw.terminal_soc_bonus_per_pct * (mean_soc_pct - 50.0))

        self._ep_reward_components["delivery"] += deliv
        self._ep_reward_components["failed"] += failed
        self._ep_reward_components["energy_cost"] += e_cost
        self._ep_reward_components["energy_used"] += e_used
        self._ep_reward_components["queue"] += queue
        self._ep_reward_components["idle_wait"] += idle_wait
        self._ep_reward_components["stress"] += stress
        self._ep_reward_components["forced_charge"] += forced
        self._ep_reward_components["terminal"] += term_r

        return float(deliv + failed + e_cost + e_used + queue + idle_wait + stress + forced + term_r)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.sim is not None
        if self.sim.done or self.sim.pending_decision_van_id is None:
            return (
                self._last_obs,
                0.0,
                True,
                False,
                {"kpis": self.sim.get_kpis(), "reward_components": dict(self._ep_reward_components)},
            )

        mask = self.action_masks()
        if not mask[action]:
            action = int(np.flatnonzero(mask)[0])

        vid = self.sim.pending_decision_van_id
        van = self.sim.vans[vid]
        base_ctd = self.k_jobs + 2 * self.m_chargers
        base_split = self.wait_action_idx + 1

        if action < self.k_jobs:
            job = self.cand_jobs[action]
            assert job is not None
            reason = (
                f"Central PPO selected {vid} for {job.id}: "
                f"SoC {van.soc*100:.0f}%, due t={job.deadline:.0f}m, weight {job.weight_kg:.0f}kg"
            )
            self.sim.apply_decision(vid, "job", job.id, reason=reason)
        elif action < self.k_jobs + self.m_chargers:
            ch = self.cand_chargers[action - self.k_jobs]
            assert ch is not None
            reason = f"Central PPO sent {vid} to {ch.id} (quick charge to 55%, current SoC {van.soc*100:.0f}%)"
            self.sim.apply_decision(vid, "charger", ch.id, reason=reason, target_soc=0.55)
        elif action < base_ctd:
            ch = self.cand_chargers[action - self.k_jobs - self.m_chargers]
            assert ch is not None
            reason = f"Central PPO sent {vid} to {ch.id} (full charge to 85%, current SoC {van.soc*100:.0f}%)"
            self.sim.apply_decision(vid, "charger", ch.id, reason=reason, target_soc=0.85)
        elif action < self.wait_action_idx:
            idx = action - base_ctd
            job = self.cand_jobs[idx]
            opt = self.cand_charge_then_job[idx]
            assert job is not None and opt is not None
            ch, tgt_soc = opt
            reason = (
                f"Central PPO selected intermediate charge at {ch.id} (to {tgt_soc*100:.0f}%) "
                f"then deliver {job.id} (direct SoC {van.soc*100:.0f}% insufficient/tight)"
            )
            self.sim.apply_decision(
                vid, "charge_then_job", ch.id, reason=reason, target_soc=tgt_soc, queued_job_id=job.id
            )
        elif action == self.wait_action_idx:
            self.sim.apply_decision(vid, "wait", None, reason=f"Central PPO deferred {vid} (wait 10m)")
        else:
            idx = action - base_split
            job = self.cand_jobs[idx]
            assert job is not None
            split_pair = self.sim.split_divisible_job(job.id)
            assert split_pair is not None
            j1, j2 = split_pair
            reason = (
                f"Central PPO split divisible package {job.id} ({job.weight_kg:.0f}kg) -> "
                f"{vid} takes {j1.id} ({j1.weight_kg:.0f}kg), {j2.id} staged for partner vehicle"
            )
            self.sim.apply_decision(vid, "job", j1.id, reason=reason)

        next_vid = self.sim.run_until_decision()
        terminated = next_vid is None or self.sim.done
        deltas = self.sim.pop_step_deltas()
        reward = self._compute_reward(deltas, terminated)

        if terminated:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
            self._last_obs = obs
            return (
                obs,
                reward,
                True,
                False,
                {"kpis": self.sim.get_kpis(), "reward_components": dict(self._ep_reward_components)},
            )

        self._refresh_candidates()
        obs = self._build_obs()
        self._last_obs = obs
        return obs, reward, False, False, {}

    def render_log(self) -> List[Dict[str, Any]]:
        return list(self.sim.event_log) if self.sim is not None else []
