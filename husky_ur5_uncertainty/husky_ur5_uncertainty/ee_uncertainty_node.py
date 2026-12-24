import math
import os
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from husky_ur5_uncertainty.ee_kinematics import HuskyUR5Kinematics


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class EEUncertaintyNode(Node):
    def __init__(self):
        super().__init__('ee_uncertainty_node')
        self.declare_parameter('joint_names', [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
        ])
        self.declare_parameter('publish_rate_hz', 50.0)
        self.declare_parameter('base_z', 0.0)
        self.declare_parameter('out_file', '')

        self.joint_names = list(self.get_parameter('joint_names').value)
        self.base_z = float(self.get_parameter('base_z').value)
        self.kin = HuskyUR5Kinematics()

        self.fh = None
        out_path = str(self.get_parameter('out_file').value).strip()
        if out_path:
            path = os.path.expanduser(out_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.fh = open(path, 'w', buffering=1)
            self.fh.write('t,sigma_ee,r3,err,ratio,nis3\n')

        self.true_base = None   # (x, y, z, yaw)
        self.true_q = None      # shape (6,)
        self.est_base = None    # (x, y, yaw)
        self.P_base = None      # shape (3, 3)
        self.est_q = None       # shape (6,)
        self.P_arm = None       # shape (6, 6)

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Ground-truth inputs (used only to publish /ee/truth_pose and evaluation error)
        self.create_subscription(PoseStamped, '/base/truth_pose', self._cb_true_base, 10)
        self.create_subscription(JointState, '/platform/joint_states', self._cb_true_joints, 10)

        # Estimator inputs (strictly free of ground-truth topics)
        self.create_subscription(PoseWithCovarianceStamped, '/base_estimator/pose', self._cb_est_base, 10)
        self.create_subscription(JointState, '/predicted_joint_states', self._cb_est_joints, qos_be)
        self.create_subscription(Float64MultiArray, '/ukf_cov', self._cb_arm_cov, qos_be)

        # Outputs
        self.pub_ee_truth = self.create_publisher(PoseStamped, '/ee/truth_pose', 10)
        self.pub_ee_est = self.create_publisher(PoseWithCovarianceStamped, '/ee/est_pose', 10)
        self.pub_ee_metrics = self.create_publisher(Float64MultiArray, '/ee/uncertainty', 10)

        dt = 1.0 / float(self.get_parameter('publish_rate_hz').value)
        self.create_timer(dt, self._step)

    def _extract_q(self, msg: JointState):
        lookup = dict(zip(msg.name, msg.position))
        if not all(n in lookup for n in self.joint_names):
            return None
        return np.array([lookup[n] for n in self.joint_names], dtype=float)

    def _cb_true_base(self, msg: PoseStamped):
        p = msg.pose.position
        self.true_base = (p.x, p.y, p.z, yaw_from_quat(msg.pose.orientation))

    def _cb_true_joints(self, msg: JointState):
        q = self._extract_q(msg)
        if q is not None:
            self.true_q = q

    def _cb_est_base(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self.est_base = (p.x, p.y, yaw_from_quat(msg.pose.pose.orientation))
        cov6 = np.array(msg.pose.covariance, dtype=float).reshape(6, 6)
        self.P_base = cov6[np.ix_([0, 1, 5], [0, 1, 5])]

    def _cb_est_joints(self, msg: JointState):
        q = self._extract_q(msg)
        if q is not None:
            self.est_q = q

    def _cb_arm_cov(self, msg: Float64MultiArray):
        if len(msg.data) == 36:
            self.P_arm = np.array(msg.data, dtype=float).reshape(6, 6)

    def _step(self):
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        stamp = self.get_clock().now().to_msg()
        p_ee_true = None

        # 1. Ground-Truth End-Effector Position
        if self.true_base is not None and self.true_q is not None:
            xb, yb, zb_true, th = self.true_base
            s_true = np.concatenate([[xb, yb, th], self.true_q])
            p_ee_true = self.kin.fk_world(s_true, base_z=zb_true)

            t_msg = PoseStamped()
            t_msg.header.stamp = stamp
            t_msg.header.frame_id = 'world'
            t_msg.pose.position.x, t_msg.pose.position.y, t_msg.pose.position.z = p_ee_true
            t_msg.pose.orientation.w = 1.0
            self.pub_ee_truth.publish(t_msg)

        # 2. Estimated EE Pose & World-Frame Covariance Merge: Sigma_ee = J P J^T
        if self.est_base is not None and self.P_base is not None and self.est_q is not None and self.P_arm is not None:
            xb, yb, th = self.est_base
            s_hat = np.concatenate([[xb, yb, th], self.est_q])

            P_joint = np.zeros((9, 9), dtype=float)
            P_joint[:3, :3] = self.P_base
            P_joint[3:, 3:] = self.P_arm

            p_ee_hat = self.kin.fk_world(s_hat, base_z=self.base_z)
            J = self.kin.jacobian_world(s_hat, base_z=self.base_z)
            Sigma_ee = J @ P_joint @ J.T

            sigma_ee = float(np.sqrt(np.trace(Sigma_ee)))
            eigvals = np.linalg.eigvalsh(Sigma_ee)
            r_3sigma = float(3.0 * np.sqrt(max(float(eigvals[-1]), 0.0)))

            est_msg = PoseWithCovarianceStamped()
            est_msg.header.stamp = stamp
            est_msg.header.frame_id = 'world'
            est_msg.pose.pose.position.x, est_msg.pose.pose.position.y, est_msg.pose.pose.position.z = p_ee_hat
            est_msg.pose.pose.orientation.w = 1.0
            cov6_out = np.zeros((6, 6), dtype=float)
            cov6_out[:3, :3] = Sigma_ee
            est_msg.pose.covariance = cov6_out.flatten().tolist()
            self.pub_ee_est.publish(est_msg)

            err_norm = float('nan')
            ratio = float('nan')
            nis_3dof = float('nan')
            if p_ee_true is not None:
                err = p_ee_hat - p_ee_true
                err_norm = float(np.linalg.norm(err))
                ratio = err_norm / sigma_ee if sigma_ee > 1e-9 else float('nan')
                try:
                    nis_3dof = float(err.T @ np.linalg.solve(Sigma_ee + 1e-12 * np.eye(3), err))
                except np.linalg.LinAlgError:
                    nis_3dof = float('nan')

            m_msg = Float64MultiArray()
            m_msg.data = [sigma_ee, r_3sigma, err_norm, ratio, nis_3dof]
            self.pub_ee_metrics.publish(m_msg)

            if self.fh is not None:
                self.fh.write('%.3f,%.5f,%.5f,%.5f,%.4f,%.4f\n' % (now_sec, *m_msg.data))

    def close(self):
        if self.fh is not None:
            self.fh.flush()
            self.fh.close()
            self.fh = None


def main(args=None):
    rclpy.init(args=args)
    node = EEUncertaintyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
