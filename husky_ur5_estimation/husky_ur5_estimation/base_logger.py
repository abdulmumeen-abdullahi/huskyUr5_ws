"""ROS 2 telemetry logger and statistical evaluator for the mobile base EKF.

Subscribes to ground-truth pose, corrupted odometry, EKF pose estimates, and
filter diagnostics over a timed simulation trial (`duration_s`). Integrates the
corrupted odometry twist from `initial_pose` as a dead-reckoning baseline,
logs per-sample raw trajectories, and appends post-warmup (`t > skip_s`)
RMSE and Normalized Innovation Squared (NIS) consistency summaries on exit.

Subscriptions:
    - `/base/truth_pose` (geometry_msgs/msg/PoseStamped): Ground-truth planar
      robot pose [x, y, yaw] in the world frame.
    - `uncomp_topic` (nav_msgs/msg/Odometry): Corrupted odometry velocities
      (v, w), integrated via unicycle kinematics from `initial_pose` to
      produce the uncompensated baseline trajectory.
    - `/base_estimator/pose` (geometry_msgs/msg/PoseWithCovarianceStamped):
      EKF posterior pose estimate and diagonal covariance entries
      (`var_x`, `var_y`, `var_yaw`).
    - `/base_estimator/diagnostics` (std_msgs/msg/Float64MultiArray): Per-fix
      filter diagnostics `[t_now, nis, trace_pxy, delay_s, n_fixes, n_too_old]`.

Outputs:
    - `<out_dir>/<run_name>/meta.json`: Serialized experiment configuration
      metadata from the `meta` parameter.
    - `<out_dir>/<run_name>/timeseries.csv`: High-rate sample log of truth,
      EKF estimates, signed/Euclidean position and yaw errors, and variances.
    - `<out_dir>/<run_name>/nis.csv`: Per-fix NIS, xy covariance trace,
      measurement latency, accepted fix count, and stale-drop count.
    - `<out_dir>/summary.csv`: Appended one-row-per-run summary containing
      `META_KEYS`, RMSE, max position error, mean NIS, fraction below 5.99,
      covariance trace statistics, and fix counters.
    - `<out_dir>/EKF_pred_results.csv`: Appended channel-wise (`x_m`, `y_m`,
      `pos_m`, `yaw_rad`) EKF vs. uncompensated dead-reckoning RMSE and
      percentage improvement.
    - `<out_dir>/EKF_nis_results.csv`: Appended 2-DOF NIS consistency metrics
      (`Mean_NIS` and two-sided 95% confidence-interval fraction via
      `scipy.stats.chi2.ppf`).
    - `<out_dir>/EKF_timeseries_plot/<profile>_<delay_ms>ms.csv`: Aligned
      truth, uncompensated, and EKF trajectories grouped by profile and delay.

Parameters:
    - `out_dir` (str): Root directory for per-run folders and summary CSVs.
    - `run_name` (str, default: 'run'): Subdirectory name for raw run files
      (auto-generated from `meta` and timestamp if empty).
    - `duration_s` (float, default: 0.0): Simulated trial duration in seconds
      before automatic shutdown (`0.0` runs until interrupted).
    - `skip_s` (float, default: 10.0): Startup transient window (s) excluded
      when computing summary RMSE and NIS metrics.
    - `meta` (str, default: '{}'): JSON-encoded experiment metadata dictionary.
    - `uncomp_topic` (str, default: '/base/odom_noisy'): Input odometry topic
      for uncompensated baseline dead-reckoning.
    - `initial_pose` (list[float], default: [0.0, 0.0, 0.0]): Initial
      `[x, y, yaw]` spawn pose used to seed dead-reckoning integration.
"""

import csv
import json
import math
import os
from datetime import datetime

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.stats import chi2
from std_msgs.msg import Float64MultiArray


META_KEYS = [
    'profile', 'delay_mean', 'delay_std', 'burst_period', 'burst_duration',
    'seed', 'fix_rate', 'fix_sigma', 'drop_prob',
    'odom_sigma_v', 'odom_sigma_w', 'odom_scale_v', 'odom_scale_w', 'odom_bias_w',
    'degraded_zone', 'zone_sigma_gain', 'outlier_prob', 'outlier_scale',
    'sigma_v', 'sigma_w', 'buffer_s',
    ]



def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class BaseLogger(Node):
    def __init__(self):
        super().__init__('base_logger')
        self.declare_parameter('out_dir', os.path.expanduser(
            '~/Projects/huskyUr5_ws/src/experiment_results/base_ur5_results_tuning'))
        self.declare_parameter('run_name', 'run')
        self.declare_parameter('duration_s', 0.0)
        self.declare_parameter('skip_s', 10.0)
        self.declare_parameter('meta', '{}')
        self.declare_parameter('uncomp_topic', '/base/odom_noisy')
        self.declare_parameter('initial_pose', [0.0, 0.0, 0.0])

        self.out_dir = os.path.expanduser(self.get_parameter('out_dir').value)
        # self.name = self.get_parameter('run_name').value
        self.duration = float(self.get_parameter('duration_s').value)
        self.skip = float(self.get_parameter('skip_s').value)
        self.meta = json.loads(self.get_parameter('meta').value)
        uncomp_topic = self.get_parameter('uncomp_topic').value
        self.init_pose = list(self.get_parameter('initial_pose').value)

        raw_name = str(self.get_parameter('run_name').value).strip()
        if not raw_name:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            if self.meta:
                profile = self.meta.get('profile', 'run')
                delay = self.meta.get('delay_mean', 0.0)
                seed = self.meta.get('seed', 0)
                raw_name = f"{profile}_d{delay}_s{seed}_{stamp}"
            else:
                raw_name = f"run_{stamp}"
        self.name = raw_name

        run_dir = os.path.join(self.out_dir, self.name)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, 'meta.json'), 'w') as f:
            json.dump(self.meta, f, indent=2)

        self.f_ts = open(os.path.join(run_dir, 'timeseries.csv'), 'w', newline='')
        self.w_ts = csv.writer(self.f_ts)
        self.w_ts.writerow(['t', 'truth_x', 'truth_y', 'truth_yaw',
                            'est_x', 'est_y', 'est_yaw',
                            'err_x', 'err_y', 'err_pos', 'err_yaw',
                            'var_x', 'var_y', 'var_yaw'])
        self.f_nis = open(os.path.join(run_dir, 'nis.csv'), 'w', newline='')
        self.w_nis = csv.writer(self.f_nis)
        self.w_nis.writerow(['t', 'nis', 'trace_pxy', 'delay_s',
                             'n_fixes', 'n_too_old'])

        self.truth, self.t0, self.done = None, None, False
        self.uncomp, self.uncomp_prev_t = None, None
        self.start_err = (float('nan'), float('nan'))
        self.ts_rows, self.nis_rows = [], []      # (t, err_pos, err_yaw), diag rows
        self.comp_rows, self.flat_ts_rows = [], []
        self.create_subscription(PoseStamped, '/base/truth_pose', self.truth_cb, 10)
        self.create_subscription(Odometry, uncomp_topic, self.uncomp_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/base_estimator/pose',
                                 self.est_cb, 10)
        self.create_subscription(Float64MultiArray, '/base_estimator/diagnostics',
                                 self.diag_cb, 10)
        self.create_timer(1.0, self.flush)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def truth_cb(self, m):
        p = m.pose.position
        self.truth = (p.x, p.y, yaw_from_quat(m.pose.orientation))


    def uncomp_cb(self, m):
        if self.uncomp is None:
            return
        t_msg = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.uncomp_prev_t is None:
            self.uncomp_prev_t = t_msg
            return
        dt = t_msg - self.uncomp_prev_t
        self.uncomp_prev_t = t_msg
        if dt <= 0.0 or dt > 1.0:
            return
        x, y, yaw = self.uncomp
        v = m.twist.twist.linear.x
        w = m.twist.twist.angular.z
        self.uncomp = (
            x + v * math.cos(yaw) * dt,
            y + v * math.sin(yaw) * dt,
            wrap(yaw + w * dt),
        )


    def est_cb(self, m):
        if self.truth is None:
            return
        t = self.now()
        tx, ty, tyaw = self.truth
        p, c = m.pose.pose.position, m.pose.covariance
        eyaw_est = yaw_from_quat(m.pose.pose.orientation)
        if self.t0 is None:
            self.t0 = t
            self.uncomp, self.uncomp_prev_t = self.truth, None
            self.start_err = (math.hypot(p.x - tx, p.y - ty), abs(wrap(eyaw_est - tyaw)))
            if self.start_err[0] > 0.25 or self.start_err[1] > 0.15:
                self.get_logger().error(
                    'START MISMATCH: estimate is %.2f m / %.2f rad from truth. '
                    'Fix initial_pose; this run is invalid.' % self.start_err
                )
        t -= self.t0
        ex, ey = p.x - tx, p.y - ty

        epos, eyaw = math.hypot(ex, ey), wrap(eyaw_est - tyaw)
        self.w_ts.writerow([t, tx, ty, tyaw, p.x, p.y, eyaw_est,
                            ex, ey, epos, eyaw, c[0], c[7], c[35]])
        self.ts_rows.append((t, epos, eyaw))
        if self.uncomp is not None:
            ux, uy, uyaw = self.uncomp
            uex, uey = ux - tx, uy - ty
            uepos, ueyaw = math.hypot(uex, uey), wrap(uyaw - tyaw)
            self.comp_rows.append((t, ex, ey, epos, eyaw, uex, uey, uepos, ueyaw))
            self.flat_ts_rows.append([t, tx, ty, tyaw, ux, uy, uyaw, p.x, p.y, eyaw_est])
        else:
            nan = float('nan')
            self.flat_ts_rows.append([t, tx, ty, tyaw, nan, nan, nan, p.x, p.y, eyaw_est])
        if self.duration > 0 and t >= self.duration:
            self.done = True

    def diag_cb(self, m):
        if self.t0 is None:
            return
        d = list(m.data)
        d[0] -= self.t0
        self.w_nis.writerow(d)
        self.nis_rows.append(d)

    def flush(self):
        self.f_ts.flush()
        self.f_nis.flush()

    def write_summary(self):
        ts = np.array(self.ts_rows).reshape(-1, 3)
        nis = np.array(self.nis_rows).reshape(-1, 6)
        ts, nis = ts[ts[:, 0] > self.skip], nis[nis[:, 0] > self.skip]
        nan = float('nan')
        row = {'run_name': self.name}
        row.update({k: self.meta.get(k, '') for k in META_KEYS})
        row.update({
            'skip_s': self.skip, 'n_samples': len(ts), 'n_nis': len(nis),
            'pos_rmse': float(np.sqrt(np.mean(ts[:, 1] ** 2))) if len(ts) else nan,
            'yaw_rmse': float(np.sqrt(np.mean(ts[:, 2] ** 2))) if len(ts) else nan,
            'pos_max': float(ts[:, 1].max()) if len(ts) else nan,
            'mean_nis': float(nis[:, 1].mean()) if len(nis) else nan,
            'nis_frac_below_5.99': float((nis[:, 1] < 5.99).mean()) if len(nis) else nan,
            'mean_trace_pxy': float(nis[:, 2].mean()) if len(nis) else nan,
            'max_trace_pxy': float(nis[:, 2].max()) if len(nis) else nan,
            'n_fixes': float(nis[-1, 4]) if len(nis) else nan,
            'n_too_old': float(nis[-1, 5]) if len(nis) else nan,

            'start_err_pos': self.start_err[0],
            'start_err_yaw': self.start_err[1],

        })
        path = os.path.join(self.out_dir, 'summary.csv')
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)



        profile = self.meta.get('profile', '')
        seed = self.meta.get('seed', '')
        delay_ms = 0 if profile == 'none' else round(float(self.meta.get('delay_mean', 0.0)) * 1000)
        burst_tag = f'_b{round(float(self.meta.get("burst_duration", 0.0)))}s' if profile == 'burst' else ''
        scenario = f'{profile}_{delay_ms}ms{burst_tag}'


        # --- Flat RMSE & Percentage Improvement Summary (EKF vs. Uncompensated) ---
        comp = np.array(self.comp_rows).reshape(-1, 9)
        comp = comp[comp[:, 0] > self.skip]
        pred_path = os.path.join(self.out_dir, 'EKF_pred_results.csv')
        pred_new = not os.path.exists(pred_path)
        channels = [
            ('x_m', 1, 5),
            ('y_m', 2, 6),
            ('pos_m', 3, 7),
            ('yaw_rad', 4, 8),
        ]
        with open(pred_path, 'a', newline='') as f:
            w = csv.writer(f)
            if pred_new:
                w.writerow(['profile', 'Scenario', 'Delay_ms', 'Channel', 'EKF_RMSE', 
                             'Uncompensated_RMSE', 'Improvement_%', 'Seed', 'Run'])
            for ch_name, est_idx, uncomp_idx in channels:
                if len(comp):
                    rmse_ekf = float(np.sqrt(np.mean(comp[:, est_idx] ** 2)))
                    rmse_unc = float(np.sqrt(np.mean(comp[:, uncomp_idx] ** 2)))
                    imp = ((rmse_unc - rmse_ekf) / rmse_unc) * 100.0 if rmse_unc > 0 else 0.0
                else:
                    rmse_ekf, rmse_unc, imp = nan, nan, nan
                w.writerow([profile, scenario, delay_ms, ch_name, f'{rmse_ekf:.6f}', 
                             f'{rmse_unc:.6f}', f'{imp:.1f}', seed, self.name])

        # --- Flat NIS Summary using scipy.stats.chi2.ppf (2-DOF position fix) ---
        lo2, hi2 = chi2.ppf(0.025, df=2), chi2.ppf(0.975, df=2)
        mean_nis_val = float(nis[:, 1].mean()) if len(nis) else nan
        frac_95ci = float(((nis[:, 1] >= lo2) & (nis[:, 1] <= hi2)).mean()) if len(nis) else nan
        nis_path = os.path.join(self.out_dir, 'EKF_nis_results.csv')
        nis_new = not os.path.exists(nis_path)
        with open(nis_path, 'a', newline='') as f:
            w = csv.writer(f)
            if nis_new:
                w.writerow(['profile', 'Scenario', 'Delay_ms', 'Channel', 'Mean_NIS', 
                             'Frac_Within_95CI', 'Seed', 'Run'])
            w.writerow([profile, scenario, delay_ms, 'POS_2DOF', f'{mean_nis_val:.4f}', 
                         f'{frac_95ci:.3f}', seed, self.name])

        # --- Flat Time-Series grouped by profile, delay, burst duration (if any), and seed ---
        ts_plot_dir = os.path.join(self.out_dir, 'EKF_timeseries_plot')
        os.makedirs(ts_plot_dir, exist_ok=True)
        burst_tag = f'_b{round(float(self.meta.get("burst_duration", 0.0)))}s' if profile == 'burst' else ''
        ts_delay_path = os.path.join(ts_plot_dir, f'{profile}_{delay_ms}ms{burst_tag}_s{seed}.csv')
        with open(ts_delay_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_sec', 'truth_x', 'truth_y', 'truth_yaw',
                        'uncomp_x', 'uncomp_y', 'uncomp_yaw',
                        'est_x', 'est_y', 'est_yaw'])
            w.writerows(self.flat_ts_rows)



    def close(self):
        self.f_ts.close()
        self.f_nis.close()
        self.write_summary()


def main(args=None):
    rclpy.init(args=args)
    node = BaseLogger()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


