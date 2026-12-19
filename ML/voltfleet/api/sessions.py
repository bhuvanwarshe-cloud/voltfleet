"""Live stepping session manager with 30-minute inactivity expiry."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.sim.engine import FleetSimulator


@dataclass
class LiveSession:
    session_id: str
    policy_name: str
    planner: Any
    sim: Optional[FleetSimulator] = None
    env: Optional[FleetEnv] = None
    obs: Any = None
    last_log_idx: int = 0
    last_active: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.last_active = time.time()


class SessionManager:
    """In-memory live simulation session store with TTL and max-session cap."""

    def __init__(self, ttl_seconds: float = 1800.0, max_sessions: int = 50) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.sessions: Dict[str, LiveSession] = {}

    def prune_expired(self) -> None:
        now = time.time()
        expired = [
            sid for sid, sess in self.sessions.items() if (now - sess.last_active) > self.ttl_seconds
        ]
        for sid in expired:
            del self.sessions[sid]

    def create(self, session: LiveSession) -> str:
        self.prune_expired()
        if len(self.sessions) >= self.max_sessions:
            oldest_id = min(self.sessions, key=lambda k: self.sessions[k].last_active)
            del self.sessions[oldest_id]
        self.sessions[session.session_id] = session
        return session.session_id

    def get(self, session_id: str) -> Optional[LiveSession]:
        self.prune_expired()
        sess = self.sessions.get(session_id)
        if sess is not None:
            sess.touch()
        return sess

    def advance(self, sess: LiveSession, to_minute: Optional[float] = None, steps: int = 1) -> Dict[str, Any]:
        """Advance live session by N decisions or until to_minute."""
        if sess.policy_name == "ppo":
            assert sess.env is not None and sess.env.sim is not None
            sim = sess.env.sim
            count = 0
            while not sim.done and (
                (to_minute is not None and sim.t < to_minute)
                or (to_minute is None and count < steps)
            ):
                mask = sess.env.action_masks()
                act = sess.planner.act(sess.obs, mask, sess.env)
                sess.obs, _, term, trunc, _ = sess.env.step(act)
                count += 1
                if term or trunc:
                    break
        else:
            assert sess.sim is not None
            sim = sess.sim
            count = 0
            while not sim.done and (
                (to_minute is not None and sim.t < to_minute)
                or (to_minute is None and count < steps)
            ):
                vid = sim.run_until_decision()
                if vid is None:
                    break
                van = sim.vans[vid]
                dtype, target_id, reason = sess.planner.decide_sim(sim, van)
                sim.apply_decision(vid, dtype, target_id, reason)
                count += 1

        new_events = sim.event_log[sess.last_log_idx :]
        sess.last_log_idx = len(sim.event_log)
        return {
            "session_id": sess.session_id,
            "t": sim.t,
            "done": sim.done,
            "new_events": new_events,
            "kpis": sim.get_kpis(),
        }

    def tick(self, sess: LiveSession, dt_min: float = 2.0) -> Dict[str, Any]:
        """Advance simulation smoothly by dt_min minutes (real-time game-loop tick)."""
        sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
        assert sim is not None
        target_t = min(sim.day_end, sim.t + max(0.5, dt_min))

        while not sim.done:
            if sim.pending_decision_van_id is None:
                vid = sim.run_until_decision(max_t=target_t)
                if vid is None:
                    break
            if sess.policy_name == "ppo":
                assert sess.env is not None
                sess.env._refresh_candidates()
                sess.obs = sess.env._build_obs()
                mask = sess.env.action_masks()
                act = sess.planner.act(sess.obs, mask, sess.env)
                # Execute single decision without jumping past target_t
                vid = sim.pending_decision_van_id
                van = sim.vans[vid]
                base_ctd = sess.env.k_jobs + 2 * sess.env.m_chargers
                base_split = sess.env.wait_action_idx + 1
                if not mask[act]:
                    act = int(mask.nonzero()[0][0])
                if act < sess.env.k_jobs:
                    job = sess.env.cand_jobs[act]
                    sim.apply_decision(vid, "job", job.id, reason=f"Central PPO selected {vid} for {job.id} ({job.weight_kg:.0f}kg)")
                elif act < sess.env.k_jobs + sess.env.m_chargers:
                    ch = sess.env.cand_chargers[act - sess.env.k_jobs]
                    sim.apply_decision(vid, "charger", ch.id, reason=f"Central PPO sent {vid} to {ch.id} (55% charge)", target_soc=0.55)
                elif act < base_ctd:
                    ch = sess.env.cand_chargers[act - sess.env.k_jobs - sess.env.m_chargers]
                    sim.apply_decision(vid, "charger", ch.id, reason=f"Central PPO sent {vid} to {ch.id} (85% charge)", target_soc=0.85)
                elif act < sess.env.wait_action_idx:
                    idx = act - base_ctd
                    job = sess.env.cand_jobs[idx]
                    ch, tgt_soc = sess.env.cand_charge_then_job[idx]
                    sim.apply_decision(vid, "charge_then_job", ch.id, reason=f"Charge at {ch.id} to {tgt_soc*100:.0f}% then deliver {job.id}", target_soc=tgt_soc, queued_job_id=job.id)
                elif act == sess.env.wait_action_idx:
                    sim.apply_decision(vid, "wait", None, reason=f"Central PPO deferred {vid} (wait 10m)")
                else:
                    idx = act - base_split
                    job = sess.env.cand_jobs[idx]
                    j1, j2 = sim.split_divisible_job(job.id)
                    sim.apply_decision(vid, "job", j1.id, reason=f"Split {job.id} -> {vid} takes {j1.id}, {j2.id} staged for partner")
            else:
                vid = sim.pending_decision_van_id
                van = sim.vans[vid]
                dtype, target_id, reason = sess.planner.decide_sim(sim, van)
                sim.apply_decision(vid, dtype, target_id, reason)

        new_events = sim.event_log[sess.last_log_idx :]
        sess.last_log_idx = len(sim.event_log)
        return {
            "session_id": sess.session_id,
            "t": round(sim.t, 2),
            "done": sim.done,
            "new_events": new_events,
            "kpis": sim.get_kpis(),
        }
