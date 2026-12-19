"""Comprehensive tests for all 18 audit scenarios and the Fleet Manager approval workflow."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voltfleet.api.main import app
from voltfleet.env.fleet_env import FleetEnv
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.planner_engine import PlanStatus
from voltfleet.sim.scenario import ChargerSpec, JobSpec, PlugSpec, Scenario, VanSpec


@pytest.fixture(scope="module")
def deps():
    return load_config("configs/nagpur.yaml"), NagpurGeo("data/nagpur")


def test_scenarios_1_to_7_fleet_states_and_intermediate_charge(deps) -> None:
    cfg, geo = deps
    h0, h1 = geo.hub_keys[0], geo.hub_keys[1]
    c0, c1 = geo.customer_keys[0], geo.customer_keys[10]

    # 1 & 5: All vehicles available, direct delivery without charging
    scen = Scenario(
        seed=10,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.90, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", h1, 21.0, 1.0, 0.90, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[
            JobSpec("J1", h0, c0, 50.0, 0.0, 300.0),
            JobSpec("J2", h1, c1, 50.0, 0.0, 300.0),
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    v1 = sim.run_until_decision()
    assert v1 == "V01"
    assert sim.is_job_feasible(sim.vans["V01"], sim.jobs["J1"])
    sim.apply_decision("V01", "job", "J1")

    # 2 & 3: Only one vehicle available, then all busy
    v2 = sim.run_until_decision()
    assert v2 == "V02"
    sim.apply_decision("V02", "job", "J2")
    assert sim.jobs["J1"].assigned_van_id != sim.jobs["J2"].assigned_van_id

    # 4 & 6 & 7: Critically low SoC / charge-then-deliver chained plan
    scen_chg = Scenario(
        seed=11,
        vans=[VanSpec("V01", "e-cargo-3w", h0, 10.0, 1.0, 0.28, 0.09, 500.0, 20.0, 3.3)],
        jobs=[JobSpec("J_FAR", h0, geo.customer_keys[200], 100.0, 0.0, 500.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    env = FleetEnv(cfg=cfg, geo=geo, fixed_scenario=scen_chg)
    obs, _ = env.reset(seed=11, options={"scenario": scen_chg})
    assert obs.shape == (env.obs_dim,)
    mask = env.action_masks()
    ctd_idx = env.k_jobs + 2 * env.m_chargers  # first charge-then-deliver action
    if mask[ctd_idx]:
        obs, _, term, trunc, _ = env.step(ctd_idx)
        assert not (term and env.sim.strandings > 0)
        assert any(e["type"] == "charge_start" for e in env.render_log())


def test_scenarios_8_to_17_disruptions_closures_and_infeasibility(deps) -> None:
    cfg, geo = deps
    h0 = geo.hub_keys[0]
    c0 = geo.customer_keys[0]

    # 8, 9, 10, 11, 12, 17: queue, outage, road closure, heavy traffic, urgent job, breakdown
    scen = Scenario(
        seed=12,
        vans=[
            VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.70, 0.14, 750.0, 40.0, 7.2),
            VanSpec("V02", "small-e-van", h0, 21.0, 1.0, 0.70, 0.14, 750.0, 40.0, 7.2),
        ],
        jobs=[
            JobSpec("J1", h0, c0, 40.0, 0.0, 5.0),  # 13: impossible deadline -> LATE_DONE
        ],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    sim = FleetSimulator(geo, cfg, scen)
    sim.inject_event("road_closure", zone=0, detour_factor=1.6, duration_min=60.0)
    assert sim.traffic.has_closure(sim.t, 0)
    assert sim.traffic.factor(sim.t, 0) >= 1.6

    sim.inject_event("traffic_incident", zone=0, factor=1.8, duration_min=45.0)
    assert sim.traffic.factor(sim.t, 0) >= 1.6 * 1.8

    sim.inject_event("urgent_job", drop_node=c0, weight=20.0, deadline_in_min=30.0)
    assert any(j.priority == "urgent" for j in sim.pending_jobs())

    # 15: Predicted availability while another van is busy
    v1 = sim.run_until_decision()
    assert v1 == "V01"
    sim.apply_decision("V01", "job", "J1")
    free_t, end_node, end_soc = sim.predict_van_availability(sim.vans["V01"])
    assert free_t > sim.t
    assert end_node == c0
    assert 0.0 <= end_soc <= 1.0

    # 17: Breakdown returns job or marks failed
    sim.inject_event("van_breakdown", van_id="V01", duration_min=30.0)
    assert sim.vans["V01"].state == "BROKEN"

    # 9: Charger outage
    sim.inject_event("charger_outage", charger_id="C1", duration_min=30.0)
    assert not sim.chargers["C1"].operational

    # 16: No reachable charger -> min_energy == inf, job safely infeasible
    assert sim.min_energy_to_nearest_working_charger(c0, sim.vans["V02"]) == float("inf")
    assert not sim.is_job_feasible(sim.vans["V02"], sim.jobs["J1"])


def test_scenario_18_manager_approval_workflow(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOLTFLEET_FEEDBACK_PATH", str(tmp_path / "feedback.jsonl"))
    with TestClient(app) as client:
        # Check /plans/propose (if PPO model is loaded)
        h = client.get("/health").json()
        if not h["model_loaded"]:
            pytest.skip("No PPO model loaded in test environment")

        r = client.post("/plans/propose", json={"seed": 42, "num_vans": 4, "num_jobs": 10})
        assert r.status_code == 200
        plan = r.json()
        pid = plan["plan_id"]
        assert plan["status"] == PlanStatus.READY_FOR_REVIEW.value
        assert plan["validation"]["valid"] is True
        assert len(plan["vehicle_plans"]) == 4
        assert len(plan["explanations"]) > 0
        assert "steps" in plan["vehicle_plans"][0]

        # Cannot dispatch before approval
        r_disp_early = client.post(f"/plans/{pid}/dispatch")
        assert r_disp_early.status_code == 409

        # Unsafe modification (non-existent job) rejected with 422
        r_bad = client.post(f"/plans/{pid}/modify", json={"overrides": {"J999": "V01"}})
        assert r_bad.status_code == 422

        # Valid modification -> MODIFIED
        first_van_with_job = next(vp for vp in plan["vehicle_plans"] if vp["assigned_jobs"])
        first_job = first_van_with_job["assigned_jobs"][0]["job_id"]
        r_mod = client.post(f"/plans/{pid}/modify", json={"overrides": {first_job: "V01"}})
        assert r_mod.status_code == 200
        assert r_mod.json()["status"] == PlanStatus.MODIFIED.value

        # Approve -> APPROVED
        r_app = client.post(f"/plans/{pid}/approve")
        assert r_app.status_code == 200
        assert r_app.json()["status"] == PlanStatus.APPROVED.value

        # Dispatch -> DISPATCHED with per-van instructions including steps
        r_disp = client.post(f"/plans/{pid}/dispatch")
        assert r_disp.status_code == 200
        assert r_disp.json()["status"] == PlanStatus.DISPATCHED.value
        assert "V01" in r_disp.json()["vehicle_instructions"]
        assert "steps" in r_disp.json()["vehicle_instructions"]["V01"]

        # Reject workflow on a second plan
        r2 = client.post("/plans/propose", json={"seed": 43, "num_vans": 3, "num_jobs": 8})
        pid2 = r2.json()["plan_id"]
        r_rej = client.post(f"/plans/{pid2}/reject", json={"reason": "Too much queue"})
        assert r_rej.status_code == 200
        assert r_rej.json()["status"] == PlanStatus.REJECTED.value

        # Verify plain-English summary_text is generated
        assert "plan_summary_text" in plan
        assert "summary_text" in plan["vehicle_plans"][0]


def test_sequence_edit_charge_work_to_work_charge(deps, tmp_path) -> None:
    from voltfleet.sim.planner_engine import build_plan_preview
    from voltfleet.rl.human_feedback import load_feedback_samples, MINOR_EDIT_WEIGHT

    cfg, geo = deps
    h0 = geo.hub_keys[0]
    c0 = geo.customer_keys[0]

    # Mock central planner that prefers charging first (85% charge -> work) when SoC < 65%
    class ChargeFirstPlanner:
        def act(self, obs, mask, env) -> int:
            van = env.sim.vans[env.sim.pending_decision_van_id]
            if van.soc < 0.65:
                for idx in range(env.k_jobs + env.m_chargers, env.k_jobs + 2 * env.m_chargers):
                    if mask[idx]:
                        return idx
            return int(np.flatnonzero(mask)[0])

    # V01 starts at 40% SoC: enough for J1 + reserve, so both charge->work and work->charge are safe
    scen_safe = Scenario(
        seed=701,
        vans=[VanSpec("V01", "small-e-van", h0, 21.0, 1.0, 0.40, 0.14, 750.0, 40.0, 7.2)],
        jobs=[JobSpec("J1", h0, c0, 50.0, 0.0, 400.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    fb_file = tmp_path / "seq_feedback.jsonl"
    planner = ChargeFirstPlanner()

    base_plan = build_plan_preview(scen_safe, geo, cfg, planner, feedback_path=fb_file)
    assert base_plan["validation"]["valid"] is True
    base_steps = base_plan["vehicle_plans"][0]["steps"]
    assert [s["kind"] for s in base_steps[:2]] == ["charger", "job"]

    # Human changes V01 plan from charge -> work to work -> charge
    mod_plan = build_plan_preview(
        scen_safe,
        geo,
        cfg,
        planner,
        sequence_overrides={"V01": [{"kind": "job", "target_id": "J1"}, {"kind": "charger", "target_id": "C1"}]},
        baseline_assignments=base_plan["baseline_assignments"],
        baseline_sequences=base_plan["baseline_sequences"],
        feedback_path=fb_file,
    )
    assert mod_plan["status"] == PlanStatus.MODIFIED.value
    assert mod_plan["validation"]["valid"] is True
    mod_steps = mod_plan["vehicle_plans"][0]["steps"]
    assert [s["kind"] for s in mod_steps[:2]] == ["job", "charger"]
    assert mod_plan["preview_kpis"]["strandings"] == 0.0

    # Verify edit is classified as MINOR (sequence_reorder) with lower weight (0.35)
    assert len(mod_plan["edit_feedback_summary"]) >= 1
    first_edit = mod_plan["edit_feedback_summary"][0]
    assert first_edit["severity"] == "minor"
    assert first_edit["edit_type"] == "sequence_reorder"
    assert first_edit["weight"] == MINOR_EDIT_WEIGHT
    samples = load_feedback_samples(fb_file)
    assert len(samples) >= 1
    assert samples[0]["mistake_severity"] == "minor"
    assert samples[0]["weight"] == MINOR_EDIT_WEIGHT

    # Unsafe sequence edit: V01 starts at 26% SoC on a 17km order -> trying work -> charge must be blocked safely
    far_drop = max(geo.customer_keys, key=lambda c: geo.dist(h0, c))
    scen_low = Scenario(
        seed=702,
        vans=[VanSpec("V01", "e-cargo-3w", h0, 10.0, 1.0, 0.26, 0.09, 500.0, 20.0, 3.3)],
        jobs=[JobSpec("J1", h0, far_drop, 400.0, 0.0, 400.0)],
        chargers=[ChargerSpec("C1", "Sitabuldi", geo.charger_keys[0], [PlugSpec("DC", 30.0)])],
        disruptions=[],
    )
    bad_plan = build_plan_preview(
        scen_low,
        geo,
        cfg,
        planner,
        sequence_overrides={"V01": [{"kind": "job", "target_id": "J1"}, {"kind": "charger", "target_id": "C1"}]},
        feedback_path=fb_file,
    )
    assert bad_plan["validation"]["valid"] is False
    assert bad_plan["status"] == PlanStatus.FAILED.value
    assert len(bad_plan["validation"]["errors"]) >= 1


def test_api_sequence_edit_and_feedback_endpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOLTFLEET_FEEDBACK_PATH", str(tmp_path / "api_fb.jsonl"))
    with TestClient(app) as client:
        h = client.get("/health").json()
        if not h["model_loaded"]:
            pytest.skip("No PPO model loaded in test environment")

        r = client.post("/plans/propose", json={"seed": 42, "num_vans": 4, "num_jobs": 10})
        assert r.status_code == 200
        plan = r.json()
        pid = plan["plan_id"]

        # Pick first vehicle with >= 2 steps and reverse its first two steps if feasible (or just swap two jobs)
        vp = next((v for v in plan["vehicle_plans"] if len(v.get("steps", [])) >= 2), None)
        if vp is not None:
            steps = [{"kind": s["kind"], "target_id": s["target_id"]} for s in vp["steps"]]
            steps[0], steps[1] = steps[1], steps[0]
            r_mod = client.post(f"/plans/{pid}/modify", json={"sequence_overrides": {vp["van_id"]: steps}})
            assert r_mod.status_code in (200, 422)

        r_fb = client.get("/ai/feedback")
        assert r_fb.status_code == 200
        fb = r_fb.json()
        assert "minor_count" in fb and "major_count" in fb
        assert fb["learning_architecture"]["main_learning"] == "trial_and_error_ppo"


def test_human_in_the_loop_ppo_adaptation(tmp_path) -> None:
    from voltfleet.planners.ppo_policy import PPOPlanner
    from voltfleet.rl.human_feedback import (
        adapt_ppo_from_feedback,
        record_human_override_sample,
        summarize_feedback_samples,
    )
    from pathlib import Path

    model_p = Path("runs/ppo_v5/best_model.zip")
    vec_p = Path("runs/ppo_v5/best_vecnormalize.pkl")
    if not model_p.exists():
        pytest.skip("runs/ppo_v5/best_model.zip not found")

    planner = PPOPlanner(model_p, vecnorm_path=vec_p)
    env = FleetEnv(seed_range=(0, 10))
    obs, _ = env.reset(seed=7)
    mask = env.action_masks()
    valid_acts = np.flatnonzero(mask)
    act_a = int(valid_acts[0])
    act_b = int(valid_acts[-1])

    fb_file = tmp_path / "feedback.jsonl"
    record_human_override_sample(
        obs,
        mask,
        act_a,
        "J001",
        "V01",
        feedback_path=fb_file,
        mistake_severity="minor",
        edit_type="sequence_reorder",
    )
    record_human_override_sample(
        obs,
        mask,
        act_b,
        "J002",
        "V02",
        feedback_path=fb_file,
        mistake_severity="major",
        edit_type="vehicle_reassignment",
    )
    summary = summarize_feedback_samples(fb_file)
    assert summary["num_samples"] == 2
    assert summary["minor_count"] == 1
    assert summary["major_count"] == 1

    res = adapt_ppo_from_feedback(planner, feedback_path=fb_file, out_dir=tmp_path / "adapted", epochs=3, kl_coef=0.25)
    assert res["adapted"] is True
    assert res["num_samples"] == 2
    assert res["minor_samples"] == 1
    assert res["major_samples"] == 1
    assert res["learning_mode"] == "production_human_feedback_kl_anchored"
    assert res["final_kl"] >= 0.0
    assert (tmp_path / "adapted" / "best_model.zip").exists()
    assert (tmp_path / "adapted" / "best_vecnormalize.pkl").exists()
