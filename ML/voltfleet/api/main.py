"""FastAPI AI & Simulation Server for VoltFleet."""

from __future__ import annotations

import csv
import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from datetime import datetime

from voltfleet.api.runs import RunStore, build_timeseries, derive_driver_state
from voltfleet.api.security import RequestContextMiddleware, authorize_request
from voltfleet.api.schemas import (
    AddJobRequest,
    CompareRequest,
    DisruptRequest,
    HealthResponse,
    LearnFeedbackRequest,
    LiveOverrideRequest,
    PlanModifyRequest,
    PlanProposeRequest,
    PlanRejectRequest,
    RunRequest,
    RunResponse,
    ScenarioRequest,
    ScenarioResponse,
    SessionCreateRequest,
)
from voltfleet.api.sessions import LiveSession, SessionManager
from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.ppo_policy import PPOPlanner
from voltfleet.planners.random_valid import RandomValidPlanner
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.rl.human_feedback import (
    FEEDBACK_FILE,
    adapt_ppo_from_feedback,
    record_human_override_sample,
    summarize_feedback_samples,
)
from voltfleet.sim.config import VoltFleetConfig, load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.planner_engine import (
    PlanStatus,
    PlanStore,
    build_plan_preview,
    format_clock,
    reconcile_plan_against_state,
)
from voltfleet.sim.scenario import JobSpec, Scenario, ScenarioGenerator
from voltfleet.sim.state_engine import (
    EventStore,
    TypedEvent,
    build_canonical_fleet_state,
    build_provenance,
    replay_events,
)


class AppState:
    cfg: VoltFleetConfig
    geo: NagpurGeo
    gen: ScenarioGenerator
    store: RunStore
    plan_store: PlanStore
    event_store: EventStore
    sessions: SessionManager
    ppo_planner: Optional[PPOPlanner] = None
    model_path: Optional[str] = None
    feedback_path: Path = FEEDBACK_FILE


state = AppState()


def _find_default_model() -> tuple[Optional[Path], Optional[Path]]:
    env_model = os.environ.get("VOLTFLEET_MODEL_PATH")
    env_vec = os.environ.get("VOLTFLEET_VECNORM_PATH")
    if env_model and Path(env_model).exists():
        return Path(env_model), Path(env_vec) if env_vec else None

    runs_dir = Path("runs")
    if runs_dir.exists():
        candidates = sorted(
            (p for p in runs_dir.rglob("best_model.zip") if "ablations" not in p.parts),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            m = candidates[0]
            for vn in ("best_vecnormalize.pkl", "vecnorm.pkl", "final_vecnormalize.pkl"):
                v = m.parent / vn
                if v.exists():
                    return m, v
            return m, None
    return None, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg_path = os.environ.get("VOLTFLEET_CONFIG_PATH", "configs/nagpur.yaml")
    data_dir = os.environ.get("VOLTFLEET_DATA_DIR", "data/nagpur")
    state.cfg = load_config(cfg_path)
    state.geo = NagpurGeo(data_dir)
    state.gen = ScenarioGenerator(state.geo, state.cfg)
    state.store = RunStore()
    db_override = os.environ.get("VOLTFLEET_DB_PATH")
    state.plan_store = PlanStore(db_path=Path(db_override) if db_override else None)
    events_path = os.environ.get("VOLTFLEET_EVENTS_PATH") or (
        str(Path(db_override).parent / "events.jsonl") if db_override else "runs/api/events.jsonl"
    )
    state.event_store = EventStore(Path(events_path))
    state.sessions = SessionManager()
    state.feedback_path = Path(os.environ.get("VOLTFLEET_FEEDBACK_PATH", str(FEEDBACK_FILE)))

    m_path, v_path = _find_default_model()
    if m_path is not None:
        try:
            state.ppo_planner = PPOPlanner(m_path, vecnorm_path=v_path, deterministic=True)
            state.model_path = str(m_path)
        except Exception as exc:
            print(f"[WARNING] Failed to load PPO model {m_path}: {exc}")
    yield


app = FastAPI(
    title="VoltFleet AI & Simulation API",
    version="0.1.0",
    description="Nagpur EV delivery fleet discrete-event simulator & MaskablePPO inference server (simulated data).",
    lifespan=lifespan,
)

app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_planner(policy: str, seed: int, allow_fallback: bool = False, is_eval: bool = False):
    if policy == "ppo":
        if state.ppo_planner is None:
            raise HTTPException(
                status_code=503,
                detail="Central PPO AI model is unavailable. Train/load a model or explicitly request allow_fallback=true.",
            )
        return state.ppo_planner
    if not is_eval and not allow_fallback:
        raise HTTPException(
            status_code=403,
            detail=f"Production endpoints use central PPO only. Use /compare for baseline evaluation or pass allow_fallback=true for explicit fallback '{policy}'.",
        )
    if policy == "rolling_horizon":
        return RollingHorizonPlanner(oracle=False)
    if policy == "nearest":
        return NearestPlanner()
    if policy == "heuristic":
        return HeuristicPlanner()
    if policy == "random":
        return RandomValidPlanner(seed=seed)
    raise HTTPException(status_code=400, detail=f"Unknown policy: {policy}")


def _resolve_scenario(
    scenario_id: Optional[str],
    seed: Optional[int],
    num_vans: Optional[int],
    num_jobs: Optional[int],
) -> Scenario:
    if scenario_id:
        scen = state.store.load_scenario(scenario_id)
        if scen is None:
            raise HTTPException(status_code=404, detail=f"Scenario {scenario_id} not found")
        return scen
    return state.gen.generate(
        seed=seed if seed is not None else 42,
        num_vans=num_vans,
        num_jobs=num_jobs,
    )


def _execute_episode(policy: str, scen: Scenario, allow_fallback: bool = False, is_eval: bool = False) -> Dict[str, Any]:
    planner = _get_planner(policy, scen.seed, allow_fallback=allow_fallback, is_eval=is_eval)
    decision_times_ms: List[float] = []

    if policy == "ppo":
        env = FleetEnv(cfg=state.cfg, geo=state.geo, fixed_scenario=scen)
        obs, _ = env.reset(seed=scen.seed, options={"scenario": scen})
        done = False
        while not done:
            mask = env.action_masks()
            t0 = time.perf_counter()
            act = planner.act(obs, mask, env)
            decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        kpis = info["kpis"]
        events = env.render_log()
    else:
        sim = FleetSimulator(state.geo, state.cfg, scen)
        while not sim.done:
            vid = sim.run_until_decision()
            if vid is None:
                break
            van = sim.vans[vid]
            t0 = time.perf_counter()
            dtype, target_id, reason = planner.decide_sim(sim, van)
            decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
            sim.apply_decision(vid, dtype, target_id, reason)
        kpis = sim.get_kpis()
        events = sim.event_log

    mean_ms = float(sum(decision_times_ms) / len(decision_times_ms)) if decision_times_ms else 0.0
    return {
        "run_id": f"run_{policy}_{scen.seed}_{uuid.uuid4().hex[:6]}",
        "policy": policy,
        "seed": scen.seed,
        "geo_mode": state.geo.geo_mode,
        "approximate_geography": state.geo.approximate_geography,
        "fallback_mode": bool(policy != "ppo" and allow_fallback),
        "inference_ms_mean": round(mean_ms, 4),
        "kpis": kpis,
        "events": events,
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    from voltfleet.sim.traffic import TrafficModel

    t_source = TrafficModel(state.cfg.traffic).source_tag
    return HealthResponse(
        status="ok",
        model_loaded=state.ppo_planner is not None,
        model_path=state.model_path,
        geo_mode=state.geo.geo_mode,
        approximate_geography=state.geo.approximate_geography,
        energy_mode=state.cfg.energy.mode,
        traffic_source=t_source,
        simulated_data=True,
    )


@app.get("/places")
def get_places() -> Dict[str, Any]:
    return state.geo.places


@app.post("/scenario", response_model=ScenarioResponse)
def create_scenario(req: ScenarioRequest) -> ScenarioResponse:
    scen = state.gen.generate(
        seed=req.seed,
        num_vans=req.num_vans,
        num_jobs=req.num_jobs,
        num_chargers=req.num_chargers,
        disruption_prob=0.25 if req.disruptions else 0.0,
    )
    sid = state.store.save_scenario(scen)
    return ScenarioResponse(
        scenario_id=sid,
        seed=scen.seed,
        num_vans=len(scen.vans),
        num_jobs=len(scen.jobs),
        num_chargers=len(scen.chargers),
        num_disruptions=len(scen.disruptions),
        metadata=scen.metadata,
    )


@app.post("/runs", response_model=RunResponse)
def create_run(req: RunRequest) -> RunResponse:
    scen = _resolve_scenario(req.scenario_id, req.seed, req.num_vans, req.num_jobs)
    run_data = _execute_episode(req.policy, scen, allow_fallback=req.allow_fallback, is_eval=False)
    state.store.save_run(run_data)
    return RunResponse(**run_data)


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    data = state.store.load_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return {
        "run_id": data["run_id"],
        "policy": data["policy"],
        "seed": data["seed"],
        "inference_ms_mean": data["inference_ms_mean"],
        "kpis": data["kpis"],
        "num_events": len(data["events"]),
    }


@app.get("/runs/{run_id}/events")
def get_run_events(
    run_id: str,
    from_t: Optional[float] = Query(default=None),
    to_t: Optional[float] = Query(default=None),
) -> Dict[str, Any]:
    data = state.store.load_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    events = data["events"]
    if from_t is not None:
        events = [e for e in events if float(e["t"]) >= from_t]
    if to_t is not None:
        events = [e for e in events if float(e["t"]) <= to_t]
    return {"run_id": run_id, "events": events}


@app.get("/runs/{run_id}/timeseries")
def get_run_timeseries(run_id: str) -> Dict[str, Any]:
    data = state.store.load_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    ts = build_timeseries(data["events"])
    ts["run_id"] = run_id
    return ts


@app.post("/compare")
def compare_policies(req: CompareRequest) -> Dict[str, Any]:
    scen = _resolve_scenario(req.scenario_id, req.seed, req.num_vans, req.num_jobs)
    policies = ["nearest", "heuristic", "rolling_horizon", "random"]
    if state.ppo_planner is not None:
        policies.append("ppo")

    results: Dict[str, Any] = {}
    for pol in policies:
        run_data = _execute_episode(pol, scen, is_eval=True)
        state.store.save_run(run_data)
        results[pol] = {
            "run_id": run_data["run_id"],
            "inference_ms_mean": run_data["inference_ms_mean"],
            "kpis": run_data["kpis"],
        }
    return {"seed": scen.seed, "results": results}


@app.get("/route")
def get_route(from_node: int = Query(alias="from"), to_node: int = Query(alias="to")) -> Dict[str, Any]:
    n = state.geo.dist_km.shape[0]
    if not (0 <= from_node < n and 0 <= to_node < n):
        raise HTTPException(status_code=400, detail=f"Node indices must be in [0, {n - 1}]")
    poly = state.geo.route_polyline(from_node, to_node)
    return {
        "from": from_node,
        "to": to_node,
        "dist_km": round(state.geo.dist(from_node, to_node), 4),
        "time_min": round(state.geo.time(from_node, to_node), 2),
        "polyline": poly,
    }


@app.get("/driver/{run_id}/{van_id}/state")
def get_driver_state(run_id: str, van_id: str, t: float = Query(default=0.0)) -> Dict[str, Any]:
    data = state.store.load_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return derive_driver_state(data["events"], van_id, t)


@app.post("/sessions")
def create_session(req: SessionCreateRequest) -> Dict[str, Any]:
    planner = _get_planner(req.policy, req.seed, allow_fallback=req.allow_fallback, is_eval=False)
    scen = state.gen.generate(seed=req.seed, num_vans=req.num_vans, num_jobs=req.num_jobs)
    sid = f"sess_{req.policy}_{uuid.uuid4().hex[:8]}"

    if req.policy == "ppo":
        env = FleetEnv(cfg=state.cfg, geo=state.geo, fixed_scenario=scen)
        obs, _ = env.reset(seed=scen.seed, options={"scenario": scen})
        sess = LiveSession(session_id=sid, policy_name=req.policy, planner=planner, env=env, obs=obs)
        t_now = env.sim.t if env.sim else 0.0
    else:
        sim = FleetSimulator(state.geo, state.cfg, scen)
        sim.run_until_decision()
        sess = LiveSession(session_id=sid, policy_name=req.policy, planner=planner, sim=sim)
        t_now = sim.t

    state.sessions.create(sess)
    return {"session_id": sid, "policy": req.policy, "seed": scen.seed, "t": t_now}


@app.post("/sessions/{session_id}/advance")
def advance_session(
    session_id: str,
    to_minute: Optional[float] = Query(default=None),
    steps: int = Query(default=1, ge=1, le=500),
) -> Dict[str, Any]:
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    return state.sessions.advance(sess, to_minute=to_minute, steps=steps)


@app.post("/sessions/{session_id}/tick")
def tick_session(
    session_id: str,
    dt_min: float = Query(default=2.0, ge=0.5, le=60.0),
) -> Dict[str, Any]:
    """Smooth real-time game-loop tick advancing simulation clock by dt_min minutes."""
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    res = state.sessions.tick(sess, dt_min=dt_min)
    res["clock_str"] = format_clock(res["t"])
    return res


@app.post("/sessions/{session_id}/add_job")
def add_job_to_session(session_id: str, req: AddJobRequest) -> Dict[str, Any]:
    """Inject a dynamic incoming delivery order mid-day into a live simulation session."""
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None
    pickup_key = state.geo.hub_keys[req.pickup_hub_idx]
    drop_key = req.drop_node if req.drop_node is not None else int(state.geo.customer_keys[len(sim.jobs) % len(state.geo.customer_keys)])
    sim.inject_event(
        "urgent_job",
        pickup_key=pickup_key,
        drop_node=drop_key,
        weight=req.weight_kg,
        deadline_in_min=req.deadline_in_min,
    )
    latest = sim.jobs[sim.job_order[-1]]
    latest.priority = req.priority
    latest.divisible = req.divisible
    return {"session_id": session_id, "job_id": latest.id, "t": sim.t, "clock_str": format_clock(sim.t)}


@app.post("/sessions/{session_id}/override")
def override_live_assignment(session_id: str, req: LiveOverrideRequest) -> Dict[str, Any]:
    """Owner overrides a pending vehicle decision in a live session and records feedback for AI learning."""
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None
    if req.van_id not in sim.vans:
        raise HTTPException(status_code=404, detail="Unknown van_id")
    van = sim.vans[req.van_id]

    if req.decision_type == "charger":
        if not req.charger_id or req.charger_id not in sim.chargers:
            raise HTTPException(status_code=404, detail="Unknown charger_id")
        ch = sim.chargers[req.charger_id]
        if not sim.is_charger_feasible(van, ch):
            raise HTTPException(status_code=422, detail=f"Unsafe override: {req.van_id} cannot safely reach {req.charger_id}")
        if sim.pending_decision_van_id != req.van_id:
            raise HTTPException(status_code=409, detail=f"Van {req.van_id} is currently {van.state} (override applies when van is awaiting decision)")
        tgt_soc = req.target_soc or state.cfg.fleet.charge_target_frac
        recorded = False
        if sess.policy_name == "ppo" and sess.env is not None:
            sess.env._refresh_candidates()
            obs = sess.env._build_obs()
            mask = sess.env.action_masks()
            ai_act = sess.planner.act(obs, mask, sess.env)
            for idx, cand_ch in enumerate(sess.env.cand_chargers):
                if cand_ch is not None and cand_ch.id == req.charger_id:
                    act_idx = sess.env.k_jobs + (sess.env.m_chargers + idx if tgt_soc >= 0.70 else idx)
                    if mask[act_idx] and act_idx != ai_act:
                        recorded = record_human_override_sample(
                            obs,
                            mask,
                            act_idx,
                            req.charger_id,
                            req.van_id,
                            feedback_path=state.feedback_path,
                            decision_type="charger",
                            target_id=req.charger_id,
                            ai_action=ai_act,
                            mistake_severity="minor",
                            edit_type="charging_preference",
                        )
                    break
        sim.apply_decision(req.van_id, "charger", req.charger_id, reason=f"Owner live override: {req.van_id} charge @ {req.charger_id}", target_soc=tgt_soc)
        return {"status": "applied", "van_id": req.van_id, "charger_id": req.charger_id, "recorded_for_learning": recorded, "severity": "minor"}

    if not req.job_id or req.job_id not in sim.jobs:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    job = sim.jobs[req.job_id]
    if not sim.is_job_feasible(van, job):
        raise HTTPException(status_code=422, detail=f"Unsafe override: {req.van_id} cannot safely complete {req.job_id} with planning reserve")

    if sim.pending_decision_van_id == req.van_id:
        recorded = False
        if sess.policy_name == "ppo" and sess.env is not None:
            sess.env._refresh_candidates()
            obs = sess.env._build_obs()
            mask = sess.env.action_masks()
            ai_act = sess.planner.act(obs, mask, sess.env)
            for idx, cj in enumerate(sess.env.cand_jobs):
                if cj is not None and cj.id == req.job_id and mask[idx]:
                    if idx != ai_act:
                        recorded = record_human_override_sample(
                            obs,
                            mask,
                            idx,
                            req.job_id,
                            req.van_id,
                            feedback_path=state.feedback_path,
                            decision_type="job",
                            target_id=req.job_id,
                            ai_action=ai_act,
                            mistake_severity="major",
                            edit_type="live_override",
                        )
                    break
        sim.apply_decision(req.van_id, "job", req.job_id, reason=f"Owner live override: {req.van_id} -> {req.job_id}")
        return {"status": "applied", "van_id": req.van_id, "job_id": req.job_id, "recorded_for_learning": recorded, "severity": "major"}

    raise HTTPException(status_code=409, detail=f"Van {req.van_id} is currently {van.state} (override applies when van is awaiting decision)")


@app.post("/sessions/{session_id}/disrupt")
def disrupt_session(session_id: str, req: DisruptRequest) -> Dict[str, Any]:
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None

    if req.type == "breakdown":
        vid = req.van_id or sim.van_order[0]
        if vid not in sim.vans:
            raise HTTPException(status_code=404, detail=f"Unknown van_id '{vid}'")
        sim.inject_event("van_breakdown", van_id=vid, duration_min=req.duration_min)
    elif req.type == "charger_outage":
        cid = req.charger_id or sim.charger_order[0]
        if cid not in sim.chargers:
            raise HTTPException(status_code=404, detail=f"Unknown charger_id '{cid}'")
        sim.inject_event("charger_outage", charger_id=cid, duration_min=req.duration_min)
    elif req.type == "traffic":
        zone = req.zone if req.zone is not None else 0
        sim.inject_event("traffic_incident", zone=zone, factor=req.factor or 1.8, duration_min=req.duration_min)
    elif req.type == "road_closure":
        zone = req.zone if req.zone is not None else 0
        sim.inject_event("road_closure", zone=zone, detour_factor=req.factor or 1.6, duration_min=req.duration_min)
    elif req.type == "urgent_job":
        drop = req.drop_node if req.drop_node is not None else state.geo.customer_keys[0]
        if not (0 <= int(drop) < state.geo.dist_km.shape[0]):
            raise HTTPException(status_code=422, detail=f"Invalid drop_node {drop}")
        sim.inject_event("urgent_job", drop_node=drop, weight=req.weight, deadline_in_min=req.deadline_in_min)
    elif req.type == "battery_drop":
        vid = req.van_id or sim.van_order[0]
        if vid not in sim.vans:
            raise HTTPException(status_code=404, detail=f"Unknown van_id '{vid}'")
        sim.inject_event("battery_drop", van_id=vid, drop_frac=req.drop_frac)
    else:
        raise HTTPException(status_code=422, detail=f"Unsupported disruption type '{req.type}'")

    return state.sessions.advance(sess, steps=1)


@app.get("/sessions/{session_id}/state")
def get_session_state(session_id: str) -> Dict[str, Any]:
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None
    vehicles = []
    for vid in sim.van_order:
        v = sim.vans[vid]
        free_t, end_node, end_soc = sim.predict_van_availability(v)
        vehicles.append(
            {
                "id": v.id,
                "van_type": v.van_type,
                "state": v.state,
                "lat": round(v.current_lat, 6),
                "lon": round(v.current_lon, 6),
                "soc_pct": round(v.soc * 100.0, 2),
                "energy_kwh": round(v.energy_kwh, 3),
                "usable_capacity_kwh": round(v.usable_capacity_kwh, 3),
                "current_payload_kg": v.current_payload_kg,
                "payload_capacity_kg": v.payload_kg,
                "current_job_id": v.current_job_id,
                "target_charger_id": v.target_charger_id,
                "leg_travelled_km": round(v.leg_travelled_km, 2),
                "leg_remaining_km": round(v.leg_remaining_km, 2),
                "predicted_free_t": round(free_t, 1),
                "predicted_free_clock": format_clock(free_t),
                "predicted_end_soc_pct": round(end_soc * 100.0, 2),
                "predicted_end_coords": list(state.geo.coords(end_node)),
            }
        )
    chargers = [
        {
            "id": ch.id,
            "name": ch.name,
            "lat": state.geo.coords(ch.node_key)[0],
            "lon": state.geo.coords(ch.node_key)[1],
            "operational": ch.operational,
            "free_plugs": sum(1 for p in ch.plugs if p.occupied_by is None),
            "total_plugs": len(ch.plugs),
            "queue": list(ch.queue),
        }
        for ch in sim.chargers.values()
    ]
    jobs = [
        {
            "id": j.id,
            "status": j.status,
            "weight_kg": j.weight_kg,
            "divisible": j.divisible,
            "priority": j.priority,
            "release_time": j.release_time,
            "release_clock": format_clock(j.release_time),
            "deadline": j.deadline,
            "deadline_clock": format_clock(j.deadline),
            "assigned_van_id": j.assigned_van_id,
            "pickup": list(state.geo.coords(j.pickup_key)),
            "drop": list(state.geo.coords(j.drop_key)),
        }
        for j in sim.jobs.values()
        if j.status != "FUTURE"
    ]
    return {
        "session_id": session_id,
        "t": round(sim.t, 2),
        "clock_str": format_clock(sim.t),
        "done": sim.done,
        "active_incidents": [{"zone": i.zone, "factor": i.factor, "until_clock": format_clock(i.end_time)} for i in sim.traffic.active_incidents],
        "active_closures": [{"zone": c.zone, "detour": c.detour_factor, "until_clock": format_clock(c.end_time)} for c in sim.traffic.active_closures],
        "future_jobs_remaining": sum(1 for j in sim.jobs.values() if j.status == "FUTURE"),
        "vehicles": vehicles,
        "chargers": chargers,
        "jobs": jobs,
        "kpis": sim.get_kpis(),
    }


@app.websocket("/ws/sessions/{session_id}")
async def ws_session(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    sess = state.sessions.get(session_id)
    if sess is None:
        await websocket.send_json({"error": "Session not found or expired"})
        await websocket.close()
        return
    try:
        while True:
            msg = await websocket.receive_json()
            if "dt_min" in msg:
                res = state.sessions.tick(sess, dt_min=float(msg["dt_min"]))
                res["clock_str"] = format_clock(res["t"])
            else:
                steps = int(msg.get("steps", 1))
                to_minute = msg.get("to_minute")
                res = state.sessions.advance(sess, to_minute=to_minute, steps=steps)
            await websocket.send_json(res)
            if res["done"]:
                break
    except WebSocketDisconnect:
        pass


@app.get("/sessions/{session_id}/canonical")
def get_session_canonical_state(
    session_id: str,
    stale_after_sec: float = Query(default=120.0, ge=1.0),
) -> Dict[str, Any]:
    """Return canonical fleet state + data quality + provenance for a live session."""
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None
    cstate = build_canonical_fleet_state(sim, operation_mode="simulation", stale_threshold_sec=stale_after_sec)
    out = cstate.to_dict()
    out["provenance"] = build_provenance(
        state.cfg,
        state.geo.geo_mode,
        sim.traffic.source_tag,
        sess.policy_name,
        sim.scenario.seed,
        operation_mode="simulation",
    )
    return out


@app.get("/sessions/{session_id}/driver/{van_id}")
def get_session_driver_view(session_id: str, van_id: str) -> Dict[str, Any]:
    """Frontend-ready driver endpoint returning live route, SoC, parcel custody, and polyline for one van."""
    sess = state.sessions.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
    sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
    assert sim is not None
    if van_id not in sim.vans:
        raise HTTPException(status_code=404, detail=f"Vehicle {van_id} not found in session {session_id}")
    van = sim.vans[van_id]
    free_t, end_node, end_soc = sim.predict_van_availability(van)
    poly = state.geo.route_polyline(van.leg_from_key, van.leg_to_key) if van.leg_from_key != van.leg_to_key else [list(state.geo.coords(van.node_key))]
    active_job = None
    if van.current_job_id and van.current_job_id in sim.jobs:
        j = sim.jobs[van.current_job_id]
        active_job = {
            "job_id": j.id,
            "status": j.status,
            "weight_kg": j.weight_kg,
            "picked_up": j.picked_up,
            "deadline_clock": format_clock(j.deadline),
            "pickup": list(state.geo.coords(j.pickup_key)),
            "drop": list(state.geo.coords(j.drop_key)),
        }
    return {
        "session_id": session_id,
        "t": round(sim.t, 2),
        "clock_str": format_clock(sim.t),
        "van_id": van.id,
        "van_type": van.van_type,
        "state": van.state,
        "lat": round(van.current_lat, 6),
        "lon": round(van.current_lon, 6),
        "soc_pct": round(van.soc * 100.0, 1),
        "energy_kwh": round(van.energy_kwh, 2),
        "usable_capacity_kwh": round(van.usable_capacity_kwh, 2),
        "current_payload_kg": round(van.current_payload_kg, 1),
        "payload_capacity_kg": round(van.payload_kg, 1),
        "leg_remaining_km": round(van.leg_remaining_km, 2),
        "predicted_free_clock": format_clock(free_t),
        "predicted_end_soc_pct": round(end_soc * 100.0, 1),
        "active_job": active_job,
        "target_charger_id": van.target_charger_id,
        "route_polyline": poly,
        "geo_mode": state.geo.geo_mode,
        "approximate_geography": state.geo.approximate_geography,
        "simulated_data": True,
    }


@app.post("/orders/import-csv")
def import_orders_csv(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Import delivery orders from CSV text (`job_id,pickup_hub_idx,drop_node,weight_kg,release_time,deadline,priority,divisible`) into a scenario."""
    authorize_request(request, "propose")
    csv_text = str(payload.get("csv_text", "")).strip()
    if not csv_text:
        raise HTTPException(status_code=422, detail="Empty csv_text")
    seed = int(payload.get("seed", 42))
    num_vans = int(payload.get("num_vans", 6))
    base_scen = state.gen.generate(seed=seed, num_vans=num_vans, num_jobs=1)

    reader = csv.DictReader(io.StringIO(csv_text))
    jobs: List[JobSpec] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(reader):
        jid = (row.get("job_id") or f"CSV_{idx + 1:03d}").strip()
        if jid in seen_ids:
            raise HTTPException(status_code=422, detail=f"Duplicate job_id '{jid}' in CSV")
        seen_ids.add(jid)
        hub_idx = int(row.get("pickup_hub_idx", 0)) % len(state.geo.hub_keys)
        drop_idx = int(row.get("drop_node", state.geo.customer_keys[idx % len(state.geo.customer_keys)]))
        if not (0 <= drop_idx < state.geo.dist_km.shape[0]):
            raise HTTPException(status_code=422, detail=f"Invalid drop_node {drop_idx} for {jid}")
        weight_kg = float(row.get("weight_kg", 50.0))
        if weight_kg <= 0.0 or weight_kg > 5000.0:
            raise HTTPException(status_code=422, detail=f"Invalid weight_kg {weight_kg} for {jid}")
        rel_t = float(row.get("release_time", 0.0))
        dead_t = float(row.get("deadline", 240.0))
        if dead_t < rel_t:
            raise HTTPException(status_code=422, detail=f"Deadline < release_time for {jid}")
        prio = str(row.get("priority", "normal")).strip().lower()
        if prio not in ("normal", "urgent"):
            prio = "normal"
        div = str(row.get("divisible", "false")).strip().lower() in ("true", "1", "yes")
        jobs.append(
            JobSpec(
                id=jid,
                pickup_key=state.geo.hub_keys[hub_idx],
                drop_key=drop_idx,
                weight_kg=weight_kg,
                release_time=rel_t,
                deadline=dead_t,
                priority=prio,
                divisible=div,
            )
        )
    if not jobs:
        raise HTTPException(status_code=422, detail="No order rows found in CSV")

    base_scen.jobs = jobs
    base_scen.metadata["imported_csv"] = True
    base_scen.metadata["num_jobs"] = len(jobs)
    sid = state.store.save_scenario(base_scen)
    return {"scenario_id": sid, "num_jobs": len(jobs), "num_vans": len(base_scen.vans), "seed": seed}


# --- Fleet Manager Approval Workflow (Propose -> Validate -> Approve -> Dispatch -> Reconcile) ---


def _record_plan_event(event_type: str, plan_id: str, payload: Dict[str, Any]) -> None:
    state.event_store.append(
        TypedEvent(
            event_id=f"{event_type}_{plan_id}_{uuid.uuid4().hex[:8]}",
            event_type=event_type,
            sim_t_min=0.0,
            wall_timestamp=datetime.now().isoformat(),
            entity_id=plan_id,
            payload=payload,
            source="synthetic",
        )
    )


@app.post("/plans/propose")
def propose_plan(
    request: Request,
    req: PlanProposeRequest,
    allow_fallback: bool = Query(default=False),
) -> Dict[str, Any]:
    authorize_request(request, "propose")
    planner = state.ppo_planner
    degraded = False
    if planner is None:
        if not allow_fallback:
            raise HTTPException(status_code=503, detail="Central PPO model not loaded (pass ?allow_fallback=true for degraded RollingHorizon mode).")
        planner = RollingHorizonPlanner(oracle=False)
        degraded = True
    scen = _resolve_scenario(req.scenario_id, req.seed, req.num_vans, req.num_jobs)
    plan = build_plan_preview(
        scen, state.geo, state.cfg, planner, feedback_path=state.feedback_path
    )
    if degraded:
        plan["dispatch_mode"] = "degraded_fallback"
    plan["scenario"] = scen.to_dict()
    state.plan_store.save(plan)
    _record_plan_event("PlanProposed", plan["plan_id"], {"version": plan.get("version", 1), "seed": scen.seed, "degraded": degraded})
    return {k: v for k, v in plan.items() if k != "scenario"}


@app.get("/plans/{plan_id}")
def get_plan(plan_id: str) -> Dict[str, Any]:
    plan = state.plan_store.load(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    return {k: v for k, v in plan.items() if k != "scenario"}


@app.post("/plans/{plan_id}/modify")
def modify_plan(
    request: Request,
    plan_id: str,
    req: PlanModifyRequest,
    allow_fallback: bool = Query(default=False),
) -> Dict[str, Any]:
    authorize_request(request, "modify")
    planner = state.ppo_planner
    degraded = False
    if planner is None:
        if not allow_fallback:
            raise HTTPException(status_code=503, detail="Central PPO model not loaded (pass ?allow_fallback=true for degraded RollingHorizon mode).")
        planner = RollingHorizonPlanner(oracle=False)
        degraded = True
    existing = state.plan_store.load(plan_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if existing["status"] in (PlanStatus.DISPATCHED.value, PlanStatus.COMPLETED.value):
        raise HTTPException(status_code=409, detail=f"Cannot modify plan in status {existing['status']}")

    scen = Scenario.from_dict(existing["scenario"])
    updated = build_plan_preview(
        scen,
        state.geo,
        state.cfg,
        planner,
        overrides=req.overrides,
        sequence_overrides=req.sequence_overrides,
        plan_id=plan_id,
        baseline_assignments=existing.get("baseline_assignments"),
        baseline_sequences=existing.get("baseline_sequences"),
        feedback_path=state.feedback_path,
    )
    if degraded:
        updated["dispatch_mode"] = "degraded_fallback"
    updated["version"] = int(existing.get("version", 1)) + 1
    updated["scenario"] = existing["scenario"]
    if not updated["validation"]["valid"]:
        raise HTTPException(status_code=422, detail=updated["validation"])
    state.plan_store.save(updated)
    _record_plan_event("PlanModified", plan_id, {"version": updated["version"]})
    return {k: v for k, v in updated.items() if k != "scenario"}


@app.post("/plans/{plan_id}/approve")
def approve_plan(
    request: Request,
    plan_id: str,
    expected_fingerprint: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    authorize_request(request, "approve")
    plan = state.plan_store.load(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if expected_fingerprint is not None and plan.get("state_fingerprint") != expected_fingerprint:
        raise HTTPException(
            status_code=409,
            detail=f"Stale approval rejected: expected fingerprint {expected_fingerprint}, got {plan.get('state_fingerprint')}",
        )
    if plan["status"] == PlanStatus.APPROVED.value:
        return {"plan_id": plan_id, "status": plan["status"], "version": plan.get("version", 1)}
    if plan["status"] not in (PlanStatus.READY_FOR_REVIEW.value, PlanStatus.MODIFIED.value):
        raise HTTPException(status_code=409, detail=f"Cannot approve plan in status {plan['status']}")
    if not plan["validation"]["valid"]:
        raise HTTPException(status_code=422, detail="Cannot approve an invalid plan")
    plan["status"] = PlanStatus.APPROVED.value
    plan["updated_at"] = datetime.now().isoformat()
    state.plan_store.save(plan)
    _record_plan_event("PlanApproved", plan_id, {"version": plan.get("version", 1)})
    return {
        "plan_id": plan_id,
        "status": plan["status"],
        "version": plan.get("version", 1),
        "state_fingerprint": plan.get("state_fingerprint"),
    }


@app.post("/plans/{plan_id}/reject")
def reject_plan(request: Request, plan_id: str, req: PlanRejectRequest) -> Dict[str, Any]:
    authorize_request(request, "reject")
    plan = state.plan_store.load(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if plan["status"] in (PlanStatus.DISPATCHED.value, PlanStatus.COMPLETED.value):
        raise HTTPException(status_code=409, detail=f"Cannot reject plan in status {plan['status']}")
    plan["status"] = PlanStatus.REJECTED.value
    plan["rejection_reason"] = req.reason
    plan["updated_at"] = datetime.now().isoformat()
    state.plan_store.save(plan)
    _record_plan_event("PlanRejected", plan_id, {"reason": req.reason})
    return {"plan_id": plan_id, "status": plan["status"], "reason": req.reason}


@app.post("/plans/{plan_id}/dispatch")
def dispatch_plan(
    request: Request,
    plan_id: str,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> Dict[str, Any]:
    authorize_request(request, "dispatch")
    if idempotency_key:
        cached = state.plan_store.get_idempotent_dispatch(idempotency_key)
        if cached is not None:
            return cached

    plan = state.plan_store.load(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if plan["status"] == PlanStatus.DISPATCHED.value and idempotency_key:
        # Idempotent replay if already dispatched
        pass
    elif plan["status"] != PlanStatus.APPROVED.value:
        raise HTTPException(
            status_code=409,
            detail=f"Only APPROVED plans can be dispatched (current status: {plan['status']})",
        )

    plan["status"] = PlanStatus.DISPATCHED.value
    plan["updated_at"] = datetime.now().isoformat()
    state.plan_store.save(plan)
    instructions = {
        vp["van_id"]: {
            "sequence_str": vp.get("sequence_str", ""),
            "steps": vp.get("steps", []),
            "assigned_jobs": vp["assigned_jobs"],
            "charging_stops": vp["charging_stops"],
        }
        for vp in plan["vehicle_plans"]
    }
    resp = {
        "plan_id": plan_id,
        "version": plan.get("version", 1),
        "status": plan["status"],
        "dispatch_mode": plan.get("dispatch_mode", "simulated"),
        "vehicle_instructions": instructions,
    }
    if idempotency_key:
        state.plan_store.save_idempotent_dispatch(idempotency_key, plan_id, resp)
    _record_plan_event("PlanDispatched", plan_id, {"version": plan.get("version", 1), "idempotency_key": idempotency_key})
    return resp


@app.post("/plans/{plan_id}/reconcile")
def reconcile_plan(plan_id: str, session_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    """Reconcile a plan's expected state & KPIs against current live session or scenario state."""
    plan = state.plan_store.load(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id} not found")
    if session_id:
        sess = state.sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found or expired")
        sim = sess.env.sim if sess.policy_name == "ppo" else sess.sim
        assert sim is not None
        fp = build_canonical_fleet_state(sim).state_fingerprint
        return reconcile_plan_against_state(plan, fp, actual_kpis=sim.get_kpis())
    return reconcile_plan_against_state(plan, plan.get("state_fingerprint", ""))


@app.get("/events")
def get_audit_events() -> Dict[str, Any]:
    """Return append-only typed audit events and reconstructed replay state."""
    events = state.event_store.list_events()
    return {"events": events[-100:], "replay": replay_events(events)}


@app.get("/ai/feedback")
def get_feedback_stats() -> Dict[str, Any]:
    summary = summarize_feedback_samples(state.feedback_path)
    summary["learning_architecture"] = {
        "main_learning": "trial_and_error_ppo",
        "production_adaptation": "severity_weighted_kl_anchored_human_feedback",
    }
    return summary


@app.post("/ai/learn-from-feedback")
def learn_from_human_feedback(request: Request, req: LearnFeedbackRequest) -> Dict[str, Any]:
    """Fine-tune the central PPO policy from recorded owner overrides (KL-anchored to trial-and-error RL)."""
    authorize_request(request, "learn")
    if state.ppo_planner is None:
        raise HTTPException(status_code=503, detail="Central PPO model not loaded.")
    result = adapt_ppo_from_feedback(
        state.ppo_planner,
        feedback_path=state.feedback_path,
        epochs=req.epochs,
        lr=req.lr,
        kl_coef=req.kl_coef,
    )
    if result.get("adapted"):
        state.model_path = result["saved_model"]
    return result


_WEB_DIR = Path("voltfleet/web")
if _WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web")
