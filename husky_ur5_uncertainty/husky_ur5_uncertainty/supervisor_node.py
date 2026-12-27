import json
import os
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
from std_msgs.msg import Bool, Float64MultiArray, Int32
from husky_ur5_uncertainty.shelf_geometry import evaluate_clearance_belief

MODE_CONTINUE = 0
MODE_SYNC_REQUEST = 1
MODE_HALT = 2


class SupervisorNode(Node):
    def __init__(self):
        super().__init__('supervisor_node')
        self.declare_parameter('policy', 'uncertainty_aware')  # no_sync | periodic_sync | send_on_delta | uncertainty_aware
        self.declare_parameter('d_safe', 0.05)
        self.declare_parameter('sync_margin', 0.08)
        self.declare_parameter('nis_thresh', 7.815)
        self.declare_parameter('halt_hysteresis', 0.02)
        self.declare_parameter('enable_halt', True)
        self.declare_parameter('periodic_sync_s', 2.5)
        self.declare_parameter('sod_delta_m', 0.35)
        self.declare_parameter('rate_hz', 50.0)
        self.declare_parameter('out_dir', '')

        self.policy = str(self.get_parameter('policy').value)
        self.d_safe = float(self.get_parameter('d_safe').value)
        self.sync_margin = float(self.get_parameter('sync_margin').value)
        self.nis_thresh = float(self.get_parameter('nis_thresh').value)
        self.halt_hysteresis = float(self.get_parameter('halt_hysteresis').value)
        self.enable_halt = bool(self.get_parameter('enable_halt').value)
        self.periodic_sync_s = float(self.get_parameter('periodic_sync_s').value)
        self.sod_delta_m = float(self.get_parameter('sod_delta_m').value)
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.dt = 1.0 / self.rate_hz

        self.out_dir = os.path.expanduser(str(self.get_parameter('out_dir').value).strip())
        self.fh = None
        self.summary_path = ''
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            self.fh = open(os.path.join(self.out_dir, 'supervisor.csv'), 'w', buffering=1)
            self.fh.write('t,mode,d_est,d_true,r3,est_margin,err_ee,nis3,est_safe,true_viol,unrec_viol,sync_count\n')
            self.summary_path = os.path.join(self.out_dir, 'supervisor_summary.json')

        self.p_ee_hat = None
        self.p_ee_true = None
        self.metrics = None  # [sigma_ee, r3, err, ratio, nis3]
        self.mode = MODE_CONTINUE
        self.halted = False
        self.sync_count = 0
        self.last_periodic_t = -1e9
        self.last_sod_pose = None
        self.last_summary_flush_t = -1e9

        # Episode counters (after 10s startup settling)
        self.t0 = None
        self.last_t = None
        self.n_samples = 0
        self.n_true_viol = 0
        self.n_unrec_viol = 0
        self.halt_time_s = 0.0
        self.sync_req_time_s = 0.0
        self.min_d_true = 1e9
        self.sq_err_sum = 0.0

        self.create_subscription(PoseWithCovarianceStamped, '/ee/est_pose', self._cb_est, 20)
        self.create_subscription(PoseStamped, '/ee/truth_pose', self._cb_true, 20)
        self.create_subscription(Float64MultiArray, '/ee/uncertainty', self._cb_metrics, 20)
        self.create_subscription(Int32, '/supervisor/sync_count', self._cb_sync_count, 10)
        self.create_subscription(TwistStamped, '/platform/cmd_vel_raw', self._cb_cmd_vel, 20)

        self.pub_cmd_vel = self.create_publisher(TwistStamped, '/platform/cmd_vel', 20)
        self.pub_mode = self.create_publisher(Int32, '/supervisor/mode', 10)
        self.pub_sync_req = self.create_publisher(Bool, '/supervisor/sync_request', 10)

        self.create_timer(self.dt, self._step)

    def _cb_est(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self.p_ee_hat = np.array([p.x, p.y, p.z], dtype=float)

    def _cb_true(self, msg: PoseStamped):
        p = msg.pose.position
        self.p_ee_true = np.array([p.x, p.y, p.z], dtype=float)

    def _cb_metrics(self, msg: Float64MultiArray):
        if len(msg.data) >= 5:
            self.metrics = [float(v) for v in msg.data[:5]]

    def _cb_sync_count(self, msg: Int32):
        self.sync_count = int(msg.data)

    def _cb_cmd_vel(self, msg: TwistStamped):
        if self.mode == MODE_HALT:
            stop = TwistStamped()
            stop.header = msg.header
            self.pub_cmd_vel.publish(stop)
        else:
            self.pub_cmd_vel.publish(msg)

    def _write_summary(self):
        if not self.summary_path:
            return
        rmse_ee = float(np.sqrt(self.sq_err_sum / self.n_samples)) if self.n_samples > 0 else float('nan')
        elapsed = (self.last_t - self.t0) if (self.t0 is not None and self.last_t is not None) else 0.0
        summary = {
            'policy': self.policy,
            'd_safe': self.d_safe,
            'sync_margin': self.sync_margin,
            'nis_thresh': self.nis_thresh,
            'halt_hysteresis': self.halt_hysteresis,
            'enable_halt': self.enable_halt,
            'periodic_sync_s': self.periodic_sync_s,
            'sod_delta_m': self.sod_delta_m,
            'task_completion_time_s': round(float(elapsed), 3),
            'n_samples': self.n_samples,
            'sync_count': self.sync_count,
            'halt_time_s': round(self.halt_time_s, 3),
            'sync_req_time_s': round(self.sync_req_time_s, 3),
            'true_violation_steps': self.n_true_viol,
            'unrecognized_violation_steps': self.n_unrec_viol,
            'unrecognized_violation_rate': round(self.n_unrec_viol / max(self.n_samples, 1), 5),
            'min_true_clearance_m': round(float(self.min_d_true), 4) if self.n_samples > 0 else None,
            'rmse_ee_m': round(rmse_ee, 4),
        }
        tmp = self.summary_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(summary, f, indent=2)
        os.replace(tmp, self.summary_path)

    def _step(self):
        if self.p_ee_hat is None or self.p_ee_true is None or self.metrics is None:
            return

        now_t = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now_t
        self.last_t = now_t

        _, r3, err_ee, _, nis3 = self.metrics
        ev = evaluate_clearance_belief(self.p_ee_hat, r3, self.p_ee_true, d_safe=self.d_safe)
        est_margin = ev['est_margin']

        req_sync = False
        if self.policy == 'no_sync':
            self.halted = False
            self.mode = MODE_CONTINUE

        elif self.policy == 'periodic_sync':
            self.halted = False
            if (now_t - self.last_periodic_t) >= self.periodic_sync_s:
                self.last_periodic_t = now_t
                req_sync = True
                self.mode = MODE_SYNC_REQUEST
            else:
                self.mode = MODE_CONTINUE

        elif self.policy == 'send_on_delta':
            self.halted = False
            if self.last_sod_pose is None or float(np.linalg.norm(self.p_ee_hat - self.last_sod_pose)) >= self.sod_delta_m:
                self.last_sod_pose = self.p_ee_hat.copy()
                req_sync = True
                self.mode = MODE_SYNC_REQUEST
            else:
                self.mode = MODE_CONTINUE

        else:  # uncertainty_aware
            if not self.enable_halt:
                self.halted = False
            elif self.halted:
                if est_margin >= (self.d_safe + self.halt_hysteresis):
                    self.halted = False
            else:
                if est_margin < self.d_safe:
                    self.halted = True

            if self.halted:
                self.mode = MODE_HALT
                req_sync = True
            elif est_margin < (self.d_safe + self.sync_margin) or nis3 > self.nis_thresh:
                self.mode = MODE_SYNC_REQUEST
                req_sync = True
            else:
                self.mode = MODE_CONTINUE

        m_msg = Int32()
        m_msg.data = self.mode
        self.pub_mode.publish(m_msg)

        if req_sync:
            s_msg = Bool()
            s_msg.data = True
            self.pub_sync_req.publish(s_msg)

        if (now_t - self.t0) > 10.0:
            self.n_samples += 1
            if ev['true_violation']:
                self.n_true_viol += 1
            if ev['unrecognized_violation']:
                self.n_unrec_viol += 1
            if self.mode == MODE_HALT:
                self.halt_time_s += self.dt
            elif self.mode == MODE_SYNC_REQUEST:
                self.sync_req_time_s += self.dt
            if ev['d_true'] < self.min_d_true:
                self.min_d_true = ev['d_true']
            if np.isfinite(err_ee):
                self.sq_err_sum += err_ee * err_ee

        if self.fh is not None:
            self.fh.write(
                '%.3f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%d,%d,%d\n' % (
                    now_t, self.mode, ev['d_est'], ev['d_true'], r3, est_margin,
                    err_ee, nis3, int(ev['est_safe']), int(ev['true_violation']),
                    int(ev['unrecognized_violation']), self.sync_count,
                )
            )

        if (now_t - self.last_summary_flush_t) >= 1.0:
            self.last_summary_flush_t = now_t
            self._write_summary()

    def close(self):
        self._write_summary()
        if self.fh is not None:
            self.fh.flush()
            self.fh.close()
            self.fh = None


def main(args=None):
    rclpy.init(args=args)
    node = SupervisorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
