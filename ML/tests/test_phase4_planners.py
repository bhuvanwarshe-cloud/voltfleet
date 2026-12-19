"""Phase 4 tests: HeuristicPlanner and RollingHorizonPlanner competitiveness & safety."""

import numpy as np

from voltfleet.planners.heuristic import HeuristicPlanner
from voltfleet.planners.nearest import NearestPlanner
from voltfleet.planners.rolling_horizon import RollingHorizonPlanner
from voltfleet.sim.config import load_config
from voltfleet.sim.engine import FleetSimulator
from voltfleet.sim.geo import NagpurGeo
from voltfleet.sim.scenario import ScenarioGenerator


def test_phase4_heuristic_and_rolling_horizon_competitive() -> None:
    cfg = load_config("configs/nagpur.yaml")
    geo = NagpurGeo("data/nagpur")
    gen = ScenarioGenerator(geo, cfg)

    n_ot, h_ot, r_ot, o_ot = [], [], [], []
    for seed in range(20000, 20015):
        scen = gen.generate(seed=seed, num_vans=6, num_jobs=30, num_chargers=6, disruption_prob=0.20)
        for lst, pl in [
            (n_ot, NearestPlanner()),
            (h_ot, HeuristicPlanner()),
            (r_ot, RollingHorizonPlanner(oracle=False)),
            (o_ot, RollingHorizonPlanner(oracle=True)),
        ]:
            sim = FleetSimulator(geo, cfg, scen)
            kpis = sim.run_episode(pl.decide_sim)
            assert kpis["strandings"] == 0.0
            lst.append(kpis["on_time_rate"])

    # Heuristic must be competitive with (not lose 17 pts to) Nearest, and RollingHorizon strong
    assert float(np.mean(h_ot)) >= float(np.mean(n_ot)) - 0.02
    assert float(np.mean(r_ot)) >= float(np.mean(n_ot)) - 0.01
    assert float(np.mean(o_ot)) >= 0.85
