"""Warehouse AABB obstacle geometry and belief-vs-truth clearance evaluation.

Provides static axis-aligned bounding boxes (AABBs) for the warehouse scene
and 3D signed-distance utilities used to evaluate end-effector obstacle
clearance against a 3-sigma uncertainty radius (`r_3sigma`) and safety floor
(`d_safe`).

Obstacles (`WAREHOUSE_OBSTACLES`):
    14 world-frame 7-tuples `(name, x_min, x_max, y_min, y_max, z_min, z_max)`
    in meters:
    - 5 tall racks (`shelf_big_0`–`shelf_big_4`, z in `[0.000, 6.000]` m).
    - 8 standard shelves (`shelf_0`–`shelf_7`, z in `[0.000, 1.800]` m).
    - 1 tabletop (`table0`, z in `[0.985, 1.015]` m).

Functions:
    box_signed_distance(p, box) -> float:
        Exact 3D signed distance (m) from point `p` `(x, y, z)` to an AABB:
        positive outside, zero on faces, and negative inside (distance to the
        nearest face).
    signed_clearance(p, obstacles=WAREHOUSE_OBSTACLES) -> tuple[float, str]:
        Returns `(min_signed_distance_m, nearest_obstacle_name)` across
        `obstacles` (initialized to `1e9, ''`).
    evaluate_clearance_belief(p_hat, r_3sigma, p_true, d_safe=0.05) -> dict:
        Compares estimated clearance at `p_hat` (against `WAREHOUSE_OBSTACLES`)
        minus `float(r_3sigma)` with ground-truth clearance at `p_true`:
        - `est_margin`: `d_est - float(r_3sigma)` (m).
        - `est_safe`: `est_margin >= d_safe`.
        - `true_violation`: `d_true < d_safe`.
        - `unrecognized_violation`: `bool(est_safe and true_violation)`.
        Returns dict with keys `d_est`, `d_true`, `obs_est`, `obs_true`,
        `est_margin`, `est_safe`, `true_violation`, and
        `unrecognized_violation`.
"""

import math
import numpy as np

# (name, x_min, x_max, y_min, y_max, z_min, z_max)
WAREHOUSE_OBSTACLES = [
    ('shelf_big_0', -10.050,  -7.950, -22.000,  -4.000,  0.000,  6.000),
    ('shelf_big_1',   4.950,   7.050, -22.000,  -4.000,  0.000,  6.000),
    ('shelf_big_2',  -3.050,  -0.950, -22.000,  -4.000,  0.000,  6.000),
    ('shelf_3',      11.200,  14.800,   4.200,   4.800,  0.000,  1.800),
    ('shelf_4',       7.700,  11.300,   4.200,   4.800,  0.000,  1.800),
    ('shelf_5',      11.200,  14.800, -21.300, -20.700,  0.000,  1.800),
    ('shelf_6',      11.200,  14.800, -15.300, -14.700,  0.000,  1.800),
    ('shelf_7',      -1.900,   1.700,  -2.300,  -1.700,  0.000,  1.800),
    ('shelf_big_3',  -5.501,  12.500,   7.943,  10.057,  0.000,  6.000),
    ('shelf_big_4', -10.301,   7.700,  16.943,  19.057,  0.000,  6.000),
    ('shelf_0',     -10.302,  -9.699,  19.200,  22.800,  0.000,  1.800),
    ('shelf_1',      -7.302,  -6.699,  21.300,  24.900,  0.000,  1.800),
    ('shelf_2',      -4.302,  -3.699,  19.200,  22.800,  0.000,  1.800),
    ('table0',      -13.450, -11.950,   6.100,   6.900,  0.985,  1.015),
]


def box_signed_distance(p, box) -> float:
    """Exact 3D signed distance from point p to an AABB (negative inside, positive outside)."""
    _, x0, x1, y0, y1, z0, z1 = box
    qx = max(x0 - p[0], 0.0, p[0] - x1)
    qy = max(y0 - p[1], 0.0, p[1] - y1)
    qz = max(z0 - p[2], 0.0, p[2] - z1)
    outside = math.sqrt(qx * qx + qy * qy + qz * qz)
    if outside > 0.0:
        return outside
    # Point is inside the box: negative distance to nearest face
    inside = min(p[0] - x0, x1 - p[0], p[1] - y0, y1 - p[1], p[2] - z0, z1 - p[2])
    return -float(inside)


def signed_clearance(p, obstacles=WAREHOUSE_OBSTACLES):
    """Return (min_signed_distance_m, nearest_obstacle_name) across all warehouse boxes."""
    best_d = 1e9
    best_name = ''
    for box in obstacles:
        d = box_signed_distance(p, box)
        if d < best_d:
            best_d = d
            best_name = box[0]
    return best_d, best_name


def evaluate_clearance_belief(p_hat, r_3sigma: float, p_true, d_safe: float = 0.05):
    """
    Evaluate Belief-vs-Truth safety consistency:
      - d_est: estimated signed clearance (m)
      - d_true: true signed clearance (m)
      - est_safe: digital twin believes worst-case 3-sigma bound clears d_safe
      - true_violation: ground-truth EE breaches d_safe
      - unrecognized_violation: twin claims safe while truth violates d_safe
    """
    d_est, obs_est = signed_clearance(p_hat)
    d_true, obs_true = signed_clearance(p_true)
    est_margin = d_est - float(r_3sigma)
    est_safe = est_margin >= d_safe
    true_violation = d_true < d_safe
    unrecognized_violation = bool(est_safe and true_violation)
    return {
        'd_est': d_est,
        'd_true': d_true,
        'obs_est': obs_est,
        'obs_true': obs_true,
        'est_margin': est_margin,
        'est_safe': est_safe,
        'true_violation': true_violation,
        'unrecognized_violation': unrecognized_violation,
    }
