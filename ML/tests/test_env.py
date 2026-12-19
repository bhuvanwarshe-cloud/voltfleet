"""Phase 4 tests: Gymnasium env_checker, determinism, masks, energy, always-wait vs nearest, speed."""

import time

import numpy as np
from gymnasium.utils.env_checker import check_env

from voltfleet.env.fleet_env import FleetEnv
from voltfleet.planners.nearest import NearestPlanner


def test_gymnasium_check_env() -> None:
    env = FleetEnv(seed_range=(0, 100), num_vans_range=(3, 5), num_jobs_range=(10, 20))
    check_env(env, skip_render_check=True)


def test_env_determinism_and_no_nan() -> None:
    env1 = FleetEnv(seed_range=(0, 100))
    env2 = FleetEnv(seed_range=(0, 100))

    obs1, _ = env1.reset(seed=42)
    obs2, _ = env2.reset(seed=42)
    assert np.allclose(obs1, obs2)
    assert obs1.dtype == np.float32
    assert np.all(np.isfinite(obs1))

    rng = np.random.default_rng(7)
    done = False
    while not done:
        m1 = env1.action_masks()
        m2 = env2.action_masks()
        assert np.array_equal(m1, m2)
        assert np.any(m1)
        act = int(rng.choice(np.flatnonzero(m1)))
        o1, r1, t1, tr1, _ = env1.step(act)
        o2, r2, t2, tr2, _ = env2.step(act)
        assert np.allclose(o1, o2)
        assert r1 == r2
        assert t1 == t2 and tr1 == tr2
        assert np.all(np.isfinite(o1))
        done = t1 or tr1


def test_masks_never_all_false_and_zero_strandings_2000_episodes() -> None:
    env = FleetEnv(seed_range=(0, 9999), num_vans_range=(3, 6), num_jobs_range=(10, 25))
    rng = np.random.default_rng(1234)
    total_steps = 0
    t0 = time.perf_counter()

    for ep in range(2000):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            mask = env.action_masks()
            assert np.any(mask), f"All-false mask at episode {ep}"
            act = int(rng.choice(np.flatnonzero(mask)))
            obs, _, term, trunc, info = env.step(act)
            total_steps += 1
            done = term or trunc
        assert info["kpis"]["strandings"] == 0.0
        for v in env.sim.vans.values():
            expected = v.start_energy_kwh + v.energy_charged_kwh - v.energy_used_kwh
            assert abs(v.energy_kwh - expected) < 1e-6

    elapsed = time.perf_counter() - t0
    sps = total_steps / max(elapsed, 1e-6)
    print(f"\n[Phase 4 Speed] {total_steps} steps in {elapsed:.2f}s => {sps:.1f} steps/sec")
    assert sps >= 750.0, f"Speed {sps:.1f} < 750 steps/sec"


def test_always_wait_worse_than_nearest() -> None:
    env = FleetEnv(seed_range=(10000, 10020))
    nearest = NearestPlanner()

    wait_returns = []
    nearest_returns = []
    for seed in range(10000, 10010):
        # Always wait (or first valid when wait capped)
        env.reset(seed=seed)
        done = False
        ret_w = 0.0
        while not done:
            mask = env.action_masks()
            wait_act = env.wait_action_idx
            act = wait_act if mask[wait_act] else int(np.flatnonzero(mask)[0])
            _, r, term, trunc, _ = env.step(act)
            ret_w += r
            done = term or trunc
        wait_returns.append(ret_w)

        # Nearest
        obs, _ = env.reset(seed=seed)
        done = False
        ret_n = 0.0
        while not done:
            mask = env.action_masks()
            act = nearest.act(obs, mask, env)
            obs, r, term, trunc, _ = env.step(act)
            ret_n += r
            done = term or trunc
        nearest_returns.append(ret_n)

    assert float(np.mean(wait_returns)) < float(np.mean(nearest_returns))
