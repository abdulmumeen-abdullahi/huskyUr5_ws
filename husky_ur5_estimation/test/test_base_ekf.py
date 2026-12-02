"""Unit tests for UnicycleEKF delayed-fix replay.

The delayed-fix replay is the riskiest piece of the estimator: it rewinds
history, inserts a fix, and re-runs every step since. If that logic is
wrong, nothing crashes—it silently produces slightly wrong estimates that
look like tuning problems, which are slow to isolate inside Gazebo due to
simulator noise, timing, and spawn-pose effects.

This suite runs in under a second with no ROS dependency and covers three
checks:
    - test_delayed_equals_in_order: Feeds identical fixes once on time and
      once 37 steps late, requiring identical final state and covariance to
      confirm exact (not approximate) delay handling.
    - test_fix_shrinks_covariance: Verifies that an update reduces position
      uncertainty and produces a non-negative NIS.
    - test_split_interval_keeps_order: Ensures a fix landing between two
      odometry steps does not scramble entry history.

Guards against replay regressions when modifying the filter and provides a
concrete verification benchmark against in-order processing.
"""

import numpy as np
from husky_ur5_estimation.base_ekf import UnicycleEKF

DT = 0.02
R = np.diag([0.05 ** 2, 0.05 ** 2])


def make():
    return UnicycleEKF(np.zeros(3), np.diag([0.01, 0.01, 0.01]), 0.0, 0.05, 0.05)


def run(delay_steps):
    ekf, rng, pending = make(), np.random.default_rng(3), []
    for k in range(1, 501):
        t = k * DT
        ekf.propagate(t, 0.5, 0.2)
        if k % 10 == 0:
            pending.append((k + delay_steps, t, rng.normal(0.0, 0.1, 2)))
        due = [p for p in pending if p[0] <= k]
        pending = [p for p in pending if p[0] > k]
        for _, t_m, z in due:
            assert ekf.add_fix(t_m, z, R) is not None
    for _, t_m, z in pending:
        ekf.add_fix(t_m, z, R)
    return ekf.estimate()


def test_delayed_equals_in_order():
    _, x0, P0 = run(0)
    _, x1, P1 = run(37)
    assert np.allclose(x0, x1, atol=1e-9)
    assert np.allclose(P0, P1, atol=1e-9)


def test_fix_shrinks_covariance():
    ekf = make()
    for k in range(1, 201):
        ekf.propagate(k * DT, 0.5, 0.0)
    before = np.trace(ekf.estimate()[2][:2, :2])
    res = ekf.add_fix(200 * DT, ekf.estimate()[1][:2], R)
    assert res['nis'] >= 0.0
    assert np.trace(ekf.estimate()[2][:2, :2]) < before


def test_split_interval_keeps_order():
    ekf = make()
    for k in range(1, 201):
        ekf.propagate(k * DT, 0.5, 0.1)
    assert ekf.add_fix(100 * DT + 0.007, np.zeros(2), R) is not None
    times = [e.t for e in ekf.entries]
    assert times == sorted(times)