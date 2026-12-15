#!/usr/bin/env python3
"""Visit a list of waypoints with Nav2 NavigateToPose (Mini-Project 2, task 2a).

Uses nav2_simple_commander (goToPose = NavigateToPose action). For every waypoint it logs
quantitative metrics, so different planners/parameters can be compared in the report:

    <out>_metrics.csv     one row per waypoint: result, time, planned path length (ComputePathToPose),
                          travelled length (from /odom), final position error (from /amcl_pose), recoveries
    <out>_trajectory.csv  estimated robot path (/amcl_pose) for plotting next to the map

Use --tag to label a run (e.g. navfn_dwb, smac_dwb, rrt_dwb), then compare rows in the CSV.

Waypoints are (x [m], y [m], yaw [deg]) in the 'map' frame. Three ways to give them:
  * --from-rviz [N]  click N points in RViz ("Publish Point" tool, Fixed Frame = map) in
                     visiting order; the yaw is computed automatically (see --yaw)
  * --waypoints      N triples on the command line
  * edit WAYPOINTS below
To get coordinates by hand:
  * RViz "Publish Point" + `ros2 topic echo /clicked_point`, or
  * from a pixel (px, py) of the .pgm (resolution/origin in the .yaml, H = image height in px):
        x = origin_x + px * resolution
        y = origin_y + (H - py) * resolution

Useful recordings for the report (RViz/Foxglove):
    ros2 bag record /amcl_pose /odom /plan /scan /tf /tf_static
"""
import argparse
import csv
import math
import os
import time

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)

# (x [m], y [m], yaw [deg]) in the 'map' frame -- replace with real values
WAYPOINTS = [
    (0.0, 0.0, 0.0),    # 1
    (0.0, 0.0, 0.0),    # 2
    (0.0, 0.0, 0.0),    # 3
    (0.0, 0.0, 0.0),    # 4
]


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def make_pose(nav, x, y, yaw_deg):
    yaw = math.radians(yaw_deg)
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.orientation.z = math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p


class Tracker:
    """Collects /odom (travelled distance) and /amcl_pose (estimated path) while a goal runs."""

    def __init__(self, nav):
        self.nav = nav
        self.odom_xy = None
        self.travel = 0.0
        self.amcl = None
        self.track = []
        self.wp = None
        self.t0 = 0.0
        nav.create_subscription(Odometry, '/odom', self._odom, qos_profile_sensor_data)
        # same QoS as the Nav2 amcl publisher
        amcl_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        nav.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._amcl, amcl_qos)

    def _odom(self, msg):
        p = msg.pose.pose.position
        if self.wp is not None and self.odom_xy is not None:
            self.travel += math.hypot(p.x - self.odom_xy[0], p.y - self.odom_xy[1])
        self.odom_xy = (p.x, p.y)

    def _amcl(self, msg):
        self.amcl = msg.pose
        if self.wp is not None:
            p = msg.pose.pose
            self.track.append((self.wp, time.time() - self.t0, p.position.x, p.position.y,
                               math.degrees(yaw_of(p.orientation))))

    def start(self, wp):
        self.wp, self.travel, self.track, self.t0 = wp, 0.0, [], time.time()

    def stop(self):
        self.wp = None

    def start_pose(self):
        if self.amcl is None:
            return None
        s = PoseStamped()
        s.header.frame_id = 'map'
        s.header.stamp = self.nav.get_clock().now().to_msg()
        s.pose = self.amcl.pose
        return s

    def error_to(self, x, y):
        if self.amcl is None:
            return float('nan')
        p = self.amcl.pose.position
        return math.hypot(p.x - x, p.y - y)


def planned_length(nav, tracker, goal):
    """Length of the path the global planner returns from the current pose to the goal."""
    start = tracker.start_pose()
    if start is None:
        return float('nan')
    try:
        path = nav.getPath(start, goal)
    except Exception as e:                                  # planner failure must not stop the run
        nav.get_logger().warn(f'getPath failed: {e}')
        return float('nan')
    if path is None or len(path.poses) < 2:
        return float('nan')
    pts = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def go_to(nav, tracker, i, x, y, yaw):
    """Navigate to one waypoint. Returns (TaskResult, metrics dict)."""
    goal = make_pose(nav, x, y, yaw)
    planned = planned_length(nav, tracker, goal)
    nav.get_logger().info(f'Going to waypoint {i}: ({x:.2f}, {y:.2f}, {yaw:.0f} deg)')
    goal.header.stamp = nav.get_clock().now().to_msg()
    tracker.start(i)
    t0 = time.time()
    recoveries = 0
    nav.goToPose(goal)
    while not nav.isTaskComplete():                         # spins the node (callbacks run here)
        fb = nav.getFeedback()
        if fb is not None:
            recoveries = fb.number_of_recoveries
            nav.get_logger().info(
                f'  distance remaining: {fb.distance_remaining:.2f} m, '
                f'recoveries: {recoveries}', throttle_duration_sec=2.0)
    tracker.stop()
    result = nav.getResult()
    dt = time.time() - t0
    if result == TaskResult.SUCCEEDED:
        nav.get_logger().info(f'Waypoint {i} reached in {dt:.1f} s')
    elif result == TaskResult.CANCELED:
        nav.get_logger().warn(f'Waypoint {i} canceled after {dt:.1f} s')
    else:
        nav.get_logger().error(f'Waypoint {i} failed after {dt:.1f} s')
    metrics = dict(wp=i, goal_x=x, goal_y=y, goal_yaw_deg=yaw, result=result.name,
                   time_s=round(dt, 2), planned_len_m=round(planned, 3),
                   travelled_len_m=round(tracker.travel, 3),
                   final_error_m=round(tracker.error_to(x, y), 3), recoveries=recoveries)
    return result, metrics


def collect_clicked_points(nav, tracker, n, yaw_mode):
    """Wait for n points from the RViz "Publish Point" tool (/clicked_point).

    Publish Point only sets x, y, so the yaw is chosen here: 'travel' = direction of travel
    (from the robot's pose to point 1, then from each point to the next), 'zero' = 0 deg.
    """
    pts = []

    def cb(msg):
        if msg.header.frame_id != 'map':
            nav.get_logger().warn(f"Ignored point in frame '{msg.header.frame_id}': "
                                  "set the RViz Fixed Frame to 'map'")
            return
        pts.append((msg.point.x, msg.point.y))
        nav.get_logger().info(f'Point {len(pts)}/{n}: ({msg.point.x:.2f}, {msg.point.y:.2f})')

    sub = nav.create_subscription(PointStamped, '/clicked_point', cb, 10)
    nav.get_logger().info(f'Click {n} waypoints in RViz with "Publish Point", in visiting order...')
    while len(pts) < n:
        rclpy.spin_once(nav, timeout_sec=0.2)
    nav.destroy_subscription(sub)

    waypoints = []
    for k, (x, y) in enumerate(pts):
        yaw = 0.0
        if yaw_mode == 'travel':
            if k > 0:
                px, py = pts[k - 1]
            elif tracker.amcl is not None:
                px, py = tracker.amcl.pose.position.x, tracker.amcl.pose.position.y
            else:
                px, py = x, y                               # no reference: keep yaw 0
            if (px, py) != (x, y):
                yaw = math.degrees(math.atan2(y - py, x - px))
        waypoints.append((x, y, yaw))
    flat = ' '.join(f'{x:.3f} {y:.3f} {yaw:.1f}' for x, y, yaw in waypoints)
    nav.get_logger().info(f'To repeat this run without clicking: --waypoints {flat}')
    return waypoints


def append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


METRIC_FIELDS = ['tag', 'wp', 'goal_x', 'goal_y', 'goal_yaw_deg', 'result', 'time_s',
                 'planned_len_m', 'travelled_len_m', 'final_error_m', 'recoveries']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--waypoints', type=float, nargs='+', metavar='X_Y_YAW',
                    help='waypoints as consecutive triples: x1 y1 yaw1 x2 y2 yaw2 ...')
    ap.add_argument('--from-rviz', type=int, nargs='?', const=4, default=None, metavar='N',
                    help='read N waypoints (default 4) clicked in RViz with "Publish Point"')
    ap.add_argument('--yaw', choices=['travel', 'zero'], default='travel',
                    help='yaw for --from-rviz points: direction of travel (default) or 0')
    ap.add_argument('--initial-pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW_DEG'),
                    help='set the AMCL initial pose before navigating')
    ap.add_argument('--tag', default='run', help='label of this run (planner/parameters) for the CSV')
    ap.add_argument('--out', default='nav', help='prefix of the output CSV files')
    a = ap.parse_args()

    if a.from_rviz:
        waypoints = None                                    # collected after Nav2 is active
    elif a.waypoints:
        if len(a.waypoints) % 3:
            raise SystemExit('--waypoints needs triples: x y yaw_deg')
        w = a.waypoints
        waypoints = [tuple(w[k:k + 3]) for k in range(0, len(w), 3)]
    else:
        waypoints = WAYPOINTS
    if waypoints is not None and len(set(waypoints)) == 1 and waypoints[0] == (0.0, 0.0, 0.0):
        raise SystemExit('Give the waypoints with --from-rviz, --waypoints or WAYPOINTS first.')

    rclpy.init()
    nav = BasicNavigator()
    try:
        if a.initial_pose:
            nav.setInitialPose(make_pose(nav, *a.initial_pose))
        nav.waitUntilNav2Active()
        tracker = Tracker(nav)

        if waypoints is None:
            for _ in range(10):                             # let /amcl_pose arrive
                rclpy.spin_once(nav, timeout_sec=0.1)
            waypoints = collect_clicked_points(nav, tracker, a.from_rviz, a.yaw)
            input('Press Enter to start navigation (Ctrl+C to abort)... ')

        for i, (x, y, yaw) in enumerate(waypoints, start=1):
            result, m = go_to(nav, tracker, i, x, y, yaw)
            append_csv(f'{a.out}_metrics.csv', METRIC_FIELDS,
                       [[a.tag] + [m[k] for k in METRIC_FIELDS[1:]]])
            append_csv(f'{a.out}_trajectory.csv', ['tag', 'wp', 't_s', 'x', 'y', 'yaw_deg'],
                       [[a.tag, wp, round(t, 2), round(px, 3), round(py, 3), round(yd, 1)]
                        for wp, t, px, py, yd in tracker.track])
            if result == TaskResult.CANCELED:
                break                                       # stop everything on cancel
            # on FAILED, continue with the next waypoint
        nav.get_logger().info(f'Route finished. Metrics in {a.out}_metrics.csv')
    except KeyboardInterrupt:
        nav.get_logger().warn('Interrupted, canceling current task')
        nav.cancelTask()
    finally:
        nav.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
