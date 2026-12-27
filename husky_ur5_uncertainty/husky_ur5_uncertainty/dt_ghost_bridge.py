"""Bridge digital-twin (DT) and ground-truth (GT) states for RViz visualization.

Node `dt_ghost_bridge` (`DTGhostBridge`) separates estimated digital-twin and
ground-truth robot states into parallel TF frames and joint-state topics, and
publishes print-legible, greyscale-safe end-effector uncertainty, shelf geometry,
clearance, and status markers on `/dt/markers` at 20 Hz (0.05 s timer).
`use_sim_time` is forced `True` via `parameter_overrides`.

Behavior:
    - TF broadcasting: Publishes `gt/base_link` (from `/base/truth_pose`) and
      `dt/base_link` (from `/base_estimator/pose`) under `parent_frame`
      (default `'world'`, updated to any non-empty `frame_id` on
      `/base_estimator/pose`). Falls back to current clock time if a message
      stamp is zero.
    - Joint-state merging: Copies `/platform/joint_states` into both DT and GT
      stores and `/predicted_joint_states` into the DT store. A 1.0 s timer
      discovers and subscribes to any remaining `sensor_msgs/msg/JointState`
      topic not in `SKIP_GT_JOINTS` to populate GT arm joints. Outgoing
      messages publish `name` and `position` stamped with current clock time
      (skipped if empty).
    - Uncertainty input (`/ee/uncertainty`): Unpacks
      `[sigma_ee, r3, err_norm, ratio, nis_3dof]`; `r3` is initialized to
      `0.05` m and clamped `>= 0.01` m from `data[1]` (when `len >= 2`), and
      `nis3` is initialized to `None` and read from `data[4]` (when `len >= 5`).
    - Markers (`/dt/markers`, frame `parent_frame`, 20 Hz, tuned for white
      backgrounds and greyscale differentiation via line width, dash pattern,
      and transparency):
        - `warehouse_shelves_fill` (ids 0..N-1, `CUBE`): translucent grey fills
          for all `WAREHOUSE_OBSTACLES` AABBs (nearest slightly darker).
        - `warehouse_shelves_edges` (ids 0..N-1, `LINE_LIST`): 12-edge dark
          wireframe outlines for each AABB; the nearest obstacle to `/ee/est_pose`
          is thickened and shaded by mode.
        - `dt_uncertainty` (id 0, `SPHERE`): faint translucent 3-sigma ball at
          `/ee/est_pose` (diameter `max(0.02, 2 * r3)` m).
        - `dt_uncertainty_rings` (id 0, `LINE_LIST`): 3 orthogonal great circles
          of radius `r3` coded by mode (thin solid green for `CONTINUE`, medium
          dashed orange for `SYNC_REQUEST`, thick dark red for `HALT`).
        - `dt_clearance_line` (id 0 `LINE_LIST`, id 1 `SPHERE`): shortest line
          and wall-contact dot from `/ee/est_pose` to the nearest shelf AABB
          face when `d_est > 1e-3` m (deleted otherwise).
        - `dt_ee_trail` (id 2, `LINE_STRIP`, width `0.012` m, dark slate-blue):
          rolling history of the last 250 `/ee/est_pose` positions (if `> 1`).
        - `dt_status` (id 1, `TEXT_VIEW_FACING`): dark charcoal 3-line label
          `max(0.55, r3 + 0.30)` m above `/ee/est_pose` (scale `0.18` m)
          showing `<mode>`, `d_hat-r3s=<est_margin:.3f>m | r3s=<r3:.3f>m`, and
          `NIS3=<nis3:.2f>` (`--` until received). Lives in its own namespace
          so it can be toggled independently in RViz.

ROS Interfaces:
    Sub:    /predicted_joint_states (JointState, sensor_data QoS)
            /platform/joint_states (JointState, sensor_data QoS)
            <discovered GT JointState topics> (JointState, sensor_data QoS)
            /base/truth_pose (PoseStamped, depth 20)
            /base_estimator/pose (PoseWithCovarianceStamped, depth 20)
            /ee/est_pose (PoseWithCovarianceStamped, depth 20)
            /ee/uncertainty (Float64MultiArray, depth 20)
            /supervisor/mode (Int32, depth 10)
    Pub:    /dt/joint_states (JointState, depth 10)
            /gt/joint_states (JointState, depth 10)
            /dt/markers (MarkerArray, depth 10)
            TF: <parent_frame> -> gt/base_link, dt/base_link
"""

import math

from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from husky_ur5_uncertainty.shelf_geometry import WAREHOUSE_OBSTACLES, signed_clearance
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, Int32
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

MODE_MAP = {0: 'CONTINUE', 1: 'SYNC_REQUEST', 2: 'HALT'}
SKIP_GT_JOINTS = {
    '/predicted_joint_states', '/platform/joint_states', '/delayed_joint_states',
    '/arm/joint_states_gated', '/dt/joint_states', '/gt/joint_states',
}
OBS_BY_NAME = {box[0]: box for box in WAREHOUSE_OBSTACLES}
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

# Color + line thickness + dash style so modes remain distinct in greyscale
MODE_STYLES = {
    'CONTINUE': {
        'ring_rgba': (0.106, 0.620, 0.467, 0.95),
        'ring_width': 0.008,
        'ring_dashed': False,
        'sphere_rgba': (0.106, 0.620, 0.467, 0.08),
        'edge_rgba': (0.106, 0.620, 0.467, 1.00),
        'edge_width': 0.016,
        'clear_rgba': (0.30, 0.30, 0.30, 0.90),
    },
    'SYNC_REQUEST': {
        'ring_rgba': (0.851, 0.373, 0.008, 0.95),
        'ring_width': 0.012,
        'ring_dashed': True,
        'sphere_rgba': (0.851, 0.373, 0.008, 0.12),
        'edge_rgba': (0.851, 0.373, 0.008, 1.00),
        'edge_width': 0.022,
        'clear_rgba': (0.70, 0.30, 0.00, 1.00),
    },
    'HALT': {
        'ring_rgba': (0.75, 0.08, 0.08, 1.00),
        'ring_width': 0.018,
        'ring_dashed': False,
        'sphere_rgba': (0.75, 0.08, 0.08, 0.16),
        'edge_rgba': (0.05, 0.05, 0.05, 1.00),
        'edge_width': 0.028,
        'clear_rgba': (0.05, 0.05, 0.05, 1.00),
    },
}


def _set_rgba(color, rgba):
    color.r, color.g, color.b, color.a = rgba


def _closest_point_on_box(p, box):
    _, x0, x1, y0, y1, z0, z1 = box
    return (
        min(max(p[0], x0), x1),
        min(max(p[1], y0), y1),
        min(max(p[2], z0), z1),
    )


def _make_triaxial_rings(frame_id, stamp, center, radius, rgba, width, dashed=False, segs=36):
    cx, cy, cz = center
    m = Marker()
    m.header.frame_id, m.header.stamp = frame_id, stamp
    m.ns, m.id, m.type, m.action = 'dt_uncertainty_rings', 0, Marker.LINE_LIST, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = width
    _set_rgba(m.color, rgba)
    step = 2 if dashed else 1
    for i in range(0, segs, step):
        a0 = 2.0 * math.pi * i / segs
        a1 = 2.0 * math.pi * (i + 1) / segs
        c0, s0 = radius * math.cos(a0), radius * math.sin(a0)
        c1, s1 = radius * math.cos(a1), radius * math.sin(a1)
        m.points.extend([
            Point(x=cx + c0, y=cy + s0, z=cz), Point(x=cx + c1, y=cy + s1, z=cz),
            Point(x=cx + c0, y=cy, z=cz + s0), Point(x=cx + c1, y=cy, z=cz + s1),
            Point(x=cx, y=cy + c0, z=cz + s0), Point(x=cx, y=cy + c1, z=cz + s1),
        ])
    return m


def _make_box_edges(frame_id, stamp, mid, box, rgba, width):
    _, x0, x1, y0, y1, z0, z1 = box
    corners = (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )
    m = Marker()
    m.header.frame_id, m.header.stamp = frame_id, stamp
    m.ns, m.id, m.type, m.action = 'warehouse_shelves_edges', mid, Marker.LINE_LIST, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = width
    _set_rgba(m.color, rgba)
    for i, j in BOX_EDGES:
        m.points.append(Point(x=float(corners[i][0]), y=float(corners[i][1]), z=float(corners[i][2])))
        m.points.append(Point(x=float(corners[j][0]), y=float(corners[j][1]), z=float(corners[j][2])))
    return m


class DTGhostBridge(Node):
    def __init__(self):
        super().__init__(
            'dt_ghost_bridge',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.parent_frame = 'world'
        self.tf_broadcaster = TransformBroadcaster(self)
        self.dt_joint_pub = self.create_publisher(JointState, '/dt/joint_states', 10)
        self.gt_joint_pub = self.create_publisher(JointState, '/gt/joint_states', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/dt/markers', 10)

        self.create_subscription(JointState, '/predicted_joint_states', self._on_ukf_joints, qos_profile_sensor_data)
        self.create_subscription(JointState, '/platform/joint_states', self._on_wheel_joints, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/base/truth_pose', self._on_truth_pose, 20)
        self.create_subscription(PoseWithCovarianceStamped, '/base_estimator/pose', self._on_base_pose, 20)
        self.create_subscription(PoseWithCovarianceStamped, '/ee/est_pose', self._on_ee_pose, 20)
        self.create_subscription(Float64MultiArray, '/ee/uncertainty', self._on_uncertainty, 20)
        self.create_subscription(Int32, '/supervisor/mode', self._on_mode, 10)

        self.dt_joints = {}
        self.gt_joints = {}
        self.mode = 'CONTINUE'
        self.r3 = 0.05
        self.ee_est = None
        self.nis3 = None
        self.est_trail = []
        self._bound_gt_topics = set()

        self.create_timer(1.0, self._bind_gt_arm)
        self.create_timer(0.05, self._publish_markers)

    def _bind_gt_arm(self):
        for name, types in self.get_topic_names_and_types():
            if name not in SKIP_GT_JOINTS and name not in self._bound_gt_topics and 'sensor_msgs/msg/JointState' in types:
                self.create_subscription(JointState, name, self._on_gt_arm_joints, qos_profile_sensor_data)
                self._bound_gt_topics.add(name)
                self.get_logger().info(f'Bound physical joint topic -> {name}')

    def _pub_joints(self, pub, store):
        if not store:
            return
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = list(store.keys())
        out.position = list(store.values())
        pub.publish(out)

    def _on_wheel_joints(self, msg: JointState):
        for n, p in zip(msg.name, msg.position):
            self.dt_joints[n] = p
            self.gt_joints[n] = p
        self._pub_joints(self.dt_joint_pub, self.dt_joints)
        self._pub_joints(self.gt_joint_pub, self.gt_joints)

    def _on_ukf_joints(self, msg: JointState):
        for n, p in zip(msg.name, msg.position):
            self.dt_joints[n] = p
        self._pub_joints(self.dt_joint_pub, self.dt_joints)

    def _on_gt_arm_joints(self, msg: JointState):
        for n, p in zip(msg.name, msg.position):
            self.gt_joints[n] = p
        self._pub_joints(self.gt_joint_pub, self.gt_joints)

    def _broadcast_tf(self, child_frame: str, p, q, stamp):
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp if (stamp.sec > 0 or stamp.nanosec > 0) else self.get_clock().now().to_msg()
        tf_msg.header.frame_id = self.parent_frame
        tf_msg.child_frame_id = child_frame
        tf_msg.transform.translation.x = p.x
        tf_msg.transform.translation.y = p.y
        tf_msg.transform.translation.z = p.z
        tf_msg.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf_msg)

    def _on_truth_pose(self, msg: PoseStamped):
        self._broadcast_tf('gt/base_link', msg.pose.position, msg.pose.orientation, msg.header.stamp)

    def _on_base_pose(self, msg: PoseWithCovarianceStamped):
        if msg.header.frame_id:
            self.parent_frame = msg.header.frame_id
        self._broadcast_tf('dt/base_link', msg.pose.pose.position, msg.pose.pose.orientation, msg.header.stamp)

    def _on_ee_pose(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self.ee_est = (p.x, p.y, p.z)
        self.est_trail.append(Point(x=p.x, y=p.y, z=p.z))
        self.est_trail = self.est_trail[-250:]

    def _on_uncertainty(self, msg: Float64MultiArray):
        if len(msg.data) >= 5:
            self.r3 = max(0.01, float(msg.data[1]))
            self.nis3 = float(msg.data[4])
        elif len(msg.data) >= 2:
            self.r3 = max(0.01, float(msg.data[1]))


    def _on_mode(self, msg: Int32):
        self.mode = MODE_MAP.get(int(msg.data), f'MODE_{msg.data}')

    def _append_shelf_markers(self, arr: MarkerArray, stamp, nearest_name: str, style: dict):
        for idx, box in enumerate(WAREHOUSE_OBSTACLES):
            name, x0, x1, y0, y1, z0, z1 = box
            is_nearest = (name == nearest_name)

            fill = Marker()
            fill.header.frame_id, fill.header.stamp = self.parent_frame, stamp
            fill.ns, fill.id, fill.type, fill.action = 'warehouse_shelves_fill', idx, Marker.CUBE, Marker.ADD
            fill.pose.position.x = 0.5 * (x0 + x1)
            fill.pose.position.y = 0.5 * (y0 + y1)
            fill.pose.position.z = 0.5 * (z0 + z1)
            fill.pose.orientation.w = 1.0
            fill.scale.x = x1 - x0
            fill.scale.y = y1 - y0
            fill.scale.z = z1 - z0
            _set_rgba(fill.color, (0.72, 0.72, 0.72, 0.40) if is_nearest else (0.82, 0.82, 0.82, 0.30))
            arr.markers.append(fill)

            edge_rgba = style['edge_rgba'] if is_nearest else (0.35, 0.35, 0.35, 0.85)
            edge_w = style['edge_width'] if is_nearest else 0.012
            arr.markers.append(_make_box_edges(self.parent_frame, stamp, idx, box, edge_rgba, edge_w))

    def _publish_markers(self):
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()
        style = MODE_STYLES.get(self.mode, MODE_STYLES['CONTINUE'])

        d_est, obs_est = (None, '')
        if self.ee_est is not None:
            d_est, obs_est = signed_clearance(self.ee_est)

        self._append_shelf_markers(arr, now, obs_est, style)

        if self.ee_est is not None:
            est_margin = d_est - self.r3

            sph = Marker()
            sph.header.frame_id, sph.header.stamp = self.parent_frame, now
            sph.ns, sph.id, sph.type, sph.action = 'dt_uncertainty', 0, Marker.SPHERE, Marker.ADD
            sph.pose.position.x, sph.pose.position.y, sph.pose.position.z = self.ee_est
            sph.pose.orientation.w = 1.0
            sph.scale.x = sph.scale.y = sph.scale.z = max(0.02, 2.0 * self.r3)
            _set_rgba(sph.color, style['sphere_rgba'])
            arr.markers.append(sph)

            arr.markers.append(
                _make_triaxial_rings(
                    self.parent_frame,
                    now,
                    self.ee_est,
                    self.r3,
                    style['ring_rgba'],
                    style['ring_width'],
                    dashed=style['ring_dashed'],
                )
            )

            nearest_box = OBS_BY_NAME.get(obs_est)
            if nearest_box is not None and d_est > 1e-3:
                wall_pt = _closest_point_on_box(self.ee_est, nearest_box)

                cline = Marker()
                cline.header.frame_id, cline.header.stamp = self.parent_frame, now
                cline.ns, cline.id, cline.type, cline.action = 'dt_clearance_line', 0, Marker.LINE_LIST, Marker.ADD
                cline.pose.orientation.w = 1.0
                cline.scale.x = 0.016
                _set_rgba(cline.color, style['clear_rgba'])
                cline.points = [
                    Point(x=self.ee_est[0], y=self.ee_est[1], z=self.ee_est[2]),
                    Point(x=wall_pt[0], y=wall_pt[1], z=wall_pt[2]),
                ]
                arr.markers.append(cline)

                dot = Marker()
                dot.header.frame_id, dot.header.stamp = self.parent_frame, now
                dot.ns, dot.id, dot.type, dot.action = 'dt_clearance_line', 1, Marker.SPHERE, Marker.ADD
                dot.pose.position.x, dot.pose.position.y, dot.pose.position.z = wall_pt
                dot.pose.orientation.w = 1.0
                dot.scale.x = dot.scale.y = dot.scale.z = 0.045
                _set_rgba(dot.color, style['clear_rgba'])
                arr.markers.append(dot)
            else:
                for mid in (0, 1):
                    dm = Marker()
                    dm.header.frame_id, dm.header.stamp = self.parent_frame, now
                    dm.ns, dm.id, dm.action = 'dt_clearance_line', mid, Marker.DELETE
                    arr.markers.append(dm)

            txt = Marker()
            txt.header.frame_id, txt.header.stamp = self.parent_frame, now
            txt.ns, txt.id, txt.type, txt.action = 'dt_status', 1, Marker.TEXT_VIEW_FACING, Marker.ADD
            txt.pose.position.x = self.ee_est[0]
            txt.pose.position.y = self.ee_est[1]

            txt.pose.position.z = self.ee_est[2] + max(0.55, self.r3 + 0.30)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.14
            _set_rgba(txt.color, (0.05, 0.05, 0.05, 1.0))
            nis_str = f'{self.nis3:.2f}' if self.nis3 is not None else '--'
            txt.text = (
                f'{self.mode}\n'
                f'margin={est_margin:.3f}m\n'
                f'r3s={self.r3:.3f}m\n'
                f'NIS3={nis_str}'
            )

            arr.markers.append(txt)

        if len(self.est_trail) > 1:
            line = Marker()
            line.header.frame_id, line.header.stamp = self.parent_frame, now
            line.ns, line.id, line.type, line.action = 'dt_ee_trail', 2, Marker.LINE_STRIP, Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.012
            _set_rgba(line.color, (0.22, 0.42, 0.69, 0.85))
            line.points = self.est_trail
            arr.markers.append(line)

        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = DTGhostBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
