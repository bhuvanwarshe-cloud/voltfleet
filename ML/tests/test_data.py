"""Phase 1 tests: Nagpur data, places.json, and travel matrices."""

from pathlib import Path

import numpy as np

from scripts.build_nagpur_data import build_nagpur_dataset
from voltfleet.sim.geo import NagpurGeo


def test_build_nagpur_offline_and_matrices(tmp_path: Path) -> None:
    summary = build_nagpur_dataset(output_dir=tmp_path, seed=123, force_offline=True)
    assert summary["geo_mode"] == "fallback"
    assert summary["num_hubs"] == 3
    assert summary["num_chargers"] == 9
    assert summary["num_customers"] == 480

    geo = NagpurGeo(tmp_path)
    assert geo.dist_km.shape == (geo.time_min.shape)
    n = geo.dist_km.shape[0]
    assert n == summary["num_key_nodes"]

    # No NaNs or infinities
    assert np.all(np.isfinite(geo.dist_km))
    assert np.all(np.isfinite(geo.time_min))

    # Zero diagonal
    assert np.allclose(np.diag(geo.dist_km), 0.0)
    assert np.allclose(np.diag(geo.time_min), 0.0)

    # Symmetric in fallback mode
    assert np.allclose(geo.dist_km, geo.dist_km.T, atol=1e-5)
    assert np.allclose(geo.time_min, geo.time_min.T, atol=1e-5)

    # All hubs and chargers reachable with non-negative travel time; positive when distinct coords
    for h_key in geo.hub_keys:
        for c_key in geo.charger_keys:
            assert geo.dist(h_key, c_key) >= 0.0
            assert geo.time(h_key, c_key) >= 0.0
            if geo.coords(h_key) != geo.coords(c_key):
                assert geo.dist(h_key, c_key) > 0.0
                assert geo.time(h_key, c_key) > 0.0

    # Lazy polyline returns valid coords
    poly = geo.route_polyline(geo.hub_keys[0], geo.charger_keys[0])
    assert len(poly) >= 2
