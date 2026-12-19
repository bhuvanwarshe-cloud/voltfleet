"""Phase 3 tests: scenario generator reproducibility and baseline planners."""

from pathlib import Path

from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.random_valid import RandomValidPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import Scenario, ScenarioGenerator


def test_scenario_reproducibility_and_json(tmp_path: Path) -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)

    s1 = gen.generate(seed=42)
    s2 = gen.generate(seed=42)
    assert s1.to_dict() == s2.to_dict()

    p = tmp_path / "scen_42.json"
    s1.save_json(p)
    s3 = Scenario.load_json(p)
    assert s1.to_dict() == s3.to_dict()


def test_baselines_complete_with_zero_strandings() -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)

    for seed in [10000, 10001, 10002]:
        scen = gen.generate(seed=seed)
        for planner in [NearestPlanner(), HeuristicPlanner(), RandomValidPlanner(seed=seed)]:
            sim = FleetSimulator(geo, cfg, scen)
            kpis = sim.run_episode(planner.decide_sim)
            assert kpis["strandings"] == 0.0
            for v in sim.vans.values():
                expected = v.start_energy_kwh + v.energy_charged_kwh - v.energy_used_kwh
                assert abs(v.energy_kwh - expected) < 1e-6
