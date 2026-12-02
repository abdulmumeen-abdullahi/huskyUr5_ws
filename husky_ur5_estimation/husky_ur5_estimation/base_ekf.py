"""Discrete-time Unicycle Extended Kalman Filter (EKF) with delayed measurement replay.

Estimates the planar robot pose [x, y, yaw] by fusing high-rate odometry velocity
inputs (v, w) with asynchronous, delayed 2D position fixes z = [x, y].

Key Mechanisms:
    - Midpoint Kinematics & Joseph Covariance Update: Propagates state and input
      noise using second-order midpoint heading integration and updates state
      covariance using the numerically stable Joseph form to preserve symmetry
      and positive semi-definiteness.
    - Out-of-Sequence Measurement (OOSM) State Replay: Maintains a sliding-window
      history buffer (`buffer_s`) of odometry steps and applied fixes. When a delayed
      fix arrives for timestamp `t_m`, the filter locates the insertion point via
      binary search, splits the enclosing odometry interval if needed, evaluates the
      Normalized Innovation Squared (NIS) against the prior at `t_m`, applies the
      update, and re-propagates all subsequent odometry steps and stored fixes.
    - Staleness & Duplicate Guards: Automatically prunes states older than
      `buffer_s` and rejects fixes that fall outside the retained history window
      or duplicate an already-applied measurement timestamp.
"""

import bisect
import numpy as np


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Entry:
    """One step: the input applied over (previous t, t] and the posterior at t."""

    def __init__(self, t, v, w, x, P):
        self.t, self.v, self.w = t, v, w
        self.x, self.P = x, P
        self.z = None
        self.R = None


class UnicycleEKF:
    """State [x, y, yaw]. Inputs (v, w) from odometry. Fixes measure (x, y)."""

    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def __init__(self, x0, P0, t0, sigma_v, sigma_w, buffer_s=10.0):
        self.Qu = np.diag([sigma_v ** 2, sigma_w ** 2])
        self.buffer_s = buffer_s
        self.entries = [Entry(t0, 0.0, 0.0, np.array(x0, float),
                              np.array(P0, float))]

    def _predict(self, x, P, v, w, dt):
        thm = x[2] + 0.5 * w * dt
        c, s = np.cos(thm), np.sin(thm)
        xn = np.array([x[0] + v * c * dt, x[1] + v * s * dt, wrap(x[2] + w * dt)])
        F = np.array([[1.0, 0.0, -v * s * dt],
                      [0.0, 1.0, v * c * dt],
                      [0.0, 0.0, 1.0]])
        G = np.array([[c * dt, -0.5 * v * s * dt * dt],
                      [s * dt, 0.5 * v * c * dt * dt],
                      [0.0, dt]])
        Pn = F @ P @ F.T + G @ self.Qu @ G.T
        return xn, 0.5 * (Pn + Pn.T)

    def _update(self, x, P, z, R):
        H = self.H
        nu = z - H @ x
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        xn = x + K @ nu
        xn[2] = wrap(xn[2])
        A = np.eye(3) - K @ H
        Pn = A @ P @ A.T + K @ R @ K.T          # Joseph form
        return xn, 0.5 * (Pn + Pn.T)

    def _replay(self, j):
        """Recompute entries j.. from entry j-1, re-applying stored fixes."""
        for k in range(j, len(self.entries)):
            prev, e = self.entries[k - 1], self.entries[k]
            x, P = self._predict(prev.x, prev.P, e.v, e.w, e.t - prev.t)
            if e.z is not None:
                x, P = self._update(x, P, e.z, e.R)
            e.x, e.P = x, P

    def _prune(self):
        t_end = self.entries[-1].t
        while len(self.entries) > 2 and self.entries[1].t < t_end - self.buffer_s:
            self.entries.pop(0)

    def propagate(self, t, v, w):
        last = self.entries[-1]
        if t <= last.t:
            return False
        x, P = self._predict(last.x, last.P, v, w, t - last.t)
        self.entries.append(Entry(t, v, w, x, P))
        self._prune()
        return True

    def add_fix(self, t_m, z, R):
        """Apply a fix measured at t_m. Returns dict with NIS, or None if too old."""
        eps = 1e-9
        if t_m <= self.entries[0].t + eps:
            return None
        last = self.entries[-1]
        if t_m > last.t + eps:                   # fix newer than latest odom step
            self.propagate(t_m, last.v, last.w)
        times = [e.t for e in self.entries]
        j = bisect.bisect_left(times, t_m - eps)
        if abs(times[j] - t_m) > eps:            # split the interval (t_{j-1}, t_j]
            src = self.entries[j]
            self.entries.insert(j, Entry(t_m, src.v, src.w,
                                         src.x.copy(), src.P.copy()))
            self._replay(j)
        ent = self.entries[j]
        if ent.z is not None:                    # duplicate timestamp: ignore
            return None
        nu = z - self.H @ ent.x                  # innovation against the prior at t_m
        S = self.H @ ent.P @ self.H.T + R
        nis = float(nu @ np.linalg.solve(S, nu))
        ent.z, ent.R = np.array(z, float), np.array(R, float)
        self._replay(j)
        return {'nis': nis, 'replayed_steps': len(self.entries) - 1 - j}

    def estimate(self):
        e = self.entries[-1]
        return e.t, e.x.copy(), e.P.copy()