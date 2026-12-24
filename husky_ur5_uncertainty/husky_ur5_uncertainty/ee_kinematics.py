import numpy as np

CHAIN_SPEC = [
    {"name": "top_chassis_joint", "xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0], "axis": None, "q_idx": None},
    {"name": "riser_joint", "xyz": [0.0, 0.0, 0.15], "rpy": [0.0, 0.0, 0.0], "axis": None, "q_idx": None},
    {"name": "riser_to_ur5_joint", "xyz": [0.0, 0.0, 0.4], "rpy": [0.0, 0.0, 0.0], "axis": None, "q_idx": None},
    {"name": "ur5_base_link-base_link_inertia", "xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 3.141592653589793], "axis": None, "q_idx": None},
    {"name": "shoulder_pan_joint", "xyz": [0.0, 0.0, 0.089159], "rpy": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "q_idx": 0},
    {"name": "shoulder_lift_joint", "xyz": [0.0, 0.0, 0.0], "rpy": [1.570796327, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "q_idx": 1},
    {"name": "elbow_joint", "xyz": [-0.425, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "q_idx": 2},
    {"name": "wrist_1_joint", "xyz": [-0.39225, 0.0, 0.10915], "rpy": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "q_idx": 3},
    {"name": "wrist_2_joint", "xyz": [0.0, -0.09465, -1.941303950897609e-11], "rpy": [1.570796327, 0.0, 0.0], "axis": [0.0, 0.0, 1.0], "q_idx": 4},
    {"name": "wrist_3_joint", "xyz": [0.0, 0.0823, -1.688001216681175e-11], "rpy": [1.570796326589793, 3.141592653589793, 3.141592653589793], "axis": [0.0, 0.0, 1.0], "q_idx": 5},
    {"name": "wrist_3-flange", "xyz": [0.0, 0.0, 0.0], "rpy": [0.0, -1.5707963267948966, -1.5707963267948966], "axis": None, "q_idx": None},
    {"name": "flange-tool0", "xyz": [0.0, 0.0, 0.0], "rpy": [1.5707963267948966, 0.0, 1.5707963267948966], "axis": None, "q_idx": None},
]


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=float)


def _tf_matrix(xyz, rpy, axis=None, q: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=float)
    R = _rpy_to_rot(*rpy)
    if axis is not None and q != 0.0:
        ax = np.asarray(axis, dtype=float)
        ax = ax / np.linalg.norm(ax)
        K = np.array([
            [0.0, -ax[2], ax[1]],
            [ax[2], 0.0, -ax[0]],
            [-ax[1], ax[0], 0.0],
        ])
        R = R @ (np.eye(3) + np.sin(q) * K + (1.0 - np.cos(q)) * (K @ K))
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


class HuskyUR5Kinematics:
    """Exact Husky base_link -> riser -> UR5 -> tool0 kinematics & 3x9 Jacobian."""

    def __init__(self, chain_spec=None):
        self.chain = chain_spec if chain_spec is not None else CHAIN_SPEC

    def fk_arm_in_base(self, q: np.ndarray) -> np.ndarray:
        """Returns 3D EE position [x, y, z] in Husky base_link frame."""
        T = np.eye(4, dtype=float)
        for link in self.chain:
            q_val = q[link["q_idx"]] if link["q_idx"] is not None else 0.0
            T = T @ _tf_matrix(link["xyz"], link["rpy"], link["axis"], q_val)
        return T[:3, 3]

    def fk_world(self, s: np.ndarray, base_z: float = 0.0) -> np.ndarray:
        """
        s = [x_b, y_b, theta_b, q1, q2, q3, q4, q5, q6]
        Returns world-frame EE position [x_ee, y_ee, z_ee].
        """
        xb, yb, theta = s[0], s[1], s[2]
        p_arm = self.fk_arm_in_base(s[3:9])
        c, sn = np.cos(theta), np.sin(theta)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        return np.array([xb, yb, base_z], dtype=float) + Rz @ p_arm

    def jacobian_world(self, s: np.ndarray, base_z: float = 0.0, eps: float = 1e-6) -> np.ndarray:
        """Central finite-difference 3x9 Jacobian J = dp_ee / ds."""
        J = np.zeros((3, 9), dtype=float)
        for i in range(9):
            sp = s.copy()
            sm = s.copy()
            sp[i] += eps
            sm[i] -= eps
            J[:, i] = (self.fk_world(sp, base_z) - self.fk_world(sm, base_z)) / (2.0 * eps)
        return J
