import argparse
import math
import os
import random
import time
import matplotlib
import numpy as np
import yaml
from PIL import Image
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
ACTIONS = ['forward', 'left', 'right', 'stay']
LETTER = ['F', 'L', 'R', 'S']
HEAD = ['E', 'N', 'W', 'S']                    # heading k -> yaw = k * 90 deg
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]      # (drow, dcol) for E, N, W, S


def wrap(a):
    """wrap angle to [-pi, pi]"""
    return (a + math.pi) % (2 * math.pi) - math.pi


class GridMap:
    """functions to convert between map coordinates 
    and grid cells, and to load a map from a yaml file"""
    def __init__(self, yaml_path, cells=5, free_frac=0.7):
        with open(yaml_path) as f:
            m = yaml.safe_load(f)
        img_path = m['image']
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
        img = np.array(Image.open(img_path).convert('L'))
        self.res = float(m['resolution'])
        self.ox, self.oy = float(m['origin'][0]), float(m['origin'][1])
        self.H = img.shape[0]
        free = img >= 250                      # free ~254, unknown 205, occupied 0
        rows, cols = np.where(free)
        self.r0, r1 = rows.min(), rows.max() + 1
        self.c0, c1 = cols.min(), cols.max() + 1
        self.side = max(r1 - self.r0, c1 - self.c0) / cells        # square cells (px)
        self.side_m = self.side * self.res
        self.nr = int(math.ceil((r1 - self.r0) / self.side - 1e-9))
        self.nc = int(math.ceil((c1 - self.c0) / self.side - 1e-9))
        self.free = np.zeros((self.nr, self.nc), bool)
        for i in range(self.nr):
            for j in range(self.nc):
                a, b = self.r0 + int(i * self.side), self.r0 + int((i + 1) * self.side)
                c, d = self.c0 + int(j * self.side), self.c0 + int((j + 1) * self.side)
                self.free[i, j] = free[a:b, c:d].mean() >= free_frac

    def cell_center(self, i, j):
        """find the map coordinates of the center of cell (i, j)"""
        px = self.c0 + (j + 0.5) * self.side
        py = self.r0 + (i + 0.5) * self.side
        return self.ox + px * self.res, self.oy + (self.H - py) * self.res

    def pose_to_cell(self, x, y):
        """find the cell (i, j) that contains the map coordinates (x, y)"""
        px = (x - self.ox) / self.res
        py = self.H - (y - self.oy) / self.res
        j = int((px - self.c0) // self.side)
        i = int((py - self.r0) // self.side)
        if 0 <= i < self.nr and 0 <= j < self.nc:
            return i, j
        return None

    @property
    def n_states(self):
        """return the number of states"""
        return self.nr * self.nc * 4

    def encode(self, i, j, h):
        """encode the state (i, j, h) as a single integer"""
        return (i * self.nc + j) * 4 + h


class SimEnv:
    """a simple grid world simulator for testing the Q-learning algorithm"""
    def __init__(self, gm, goal, max_steps=80):
        self.gm, self.goal, self.max_steps = gm, goal, max_steps
        self.starts = [(i, j) for i in range(gm.nr) for j in range(gm.nc)
                       if gm.free[i, j] and (i, j) != goal]

    def reset(self):
        """reset the environment and return the initial state"""
        i, j = random.choice(self.starts)
        self.pos = (i, j, random.randrange(4))
        self.t = 0
        return self.gm.encode(*self.pos)

    def step(self, a):
        """take action a and return the new state, reward, done, and reached"""
        gm = self.gm
        i, j, h = self.pos
        r = -1
        if a == 0:
            ni, nj = i + DIRS[h][0], j + DIRS[h][1]
            if 0 <= ni < gm.nr and 0 <= nj < gm.nc and gm.free[ni, nj]:
                i, j = ni, nj
            else:
                r = -5
        elif a == 1:
            h = (h + 1) % 4
        elif a == 2:
            h = (h - 1) % 4
        self.pos = (i, j, h)
        self.t += 1
        reached = (i, j) == self.goal
        if reached:
            r = 100
        return gm.encode(i, j, h), r, reached or self.t >= self.max_steps, reached


class RobotEnv:
    """a ROS2 environment for training a robot to navigate to a goal using Q-learning"""
    def __init__(self, gm, goal, max_steps=40, v=0.15, manual_reset=False):
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped, PoseStamped, Twist, TwistStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        self.rclpy, self.Twist, self.PoseStamped = rclpy, Twist, PoseStamped
        self.gm, self.goal, self.max_steps, self.v = gm, goal, max_steps, v
        self.manual = manual_reset
        self.starts = [(i, j) for i in range(gm.nr) for j in range(gm.nc)
                       if gm.free[i, j] and (i, j) != goal]
        rclpy.init()
        self.node = rclpy.create_node('q_learning_env')
        # use the type /cmd_vel already has: TwistStamped on TurtleBot 4 / Jazzy, Twist on older robots
        self.cmd_type = self._topic_type('/cmd_vel', {'geometry_msgs/msg/TwistStamped': TwistStamped}, Twist)
        self.cmd = self.node.create_publisher(self.cmd_type, '/cmd_vel', 10)
        self.odom = self.amcl = self.scan = None
        self.node.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'odom', m), 10)
        self.node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose',   # AMCL publishes transient-local:
                                      lambda m: setattr(self, 'amcl', m),        # also get its last pose at start
                                      QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.node.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m),
                                      qos_profile_sensor_data)
        if not manual_reset:
            from nav2_simple_commander.robot_navigator import BasicNavigator
            self.nav = BasicNavigator()
            self.nav.waitUntilNav2Active()
        while self.odom is None or self.amcl is None or self.scan is None:
            self._spin()
        self.scan_yaw = self._scan_yaw()   # TurtleBot 4 lidar is mounted at +90 deg: scan angle 0 = robot's left

    # -- utilities
    def _spin(self, t=0.05):
        """spin the ROS2 node for a short time to process incoming messages"""
        self.rclpy.spin_once(self.node, timeout_sec=t)

    def _drive(self, lin=0.0, ang=0.0):
        """drive the robot with linear and angular velocities"""
        m = t = self.cmd_type()
        if hasattr(m, 'twist'):                                  # TwistStamped
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.header.frame_id = 'base_link'
            t = m.twist
        t.linear.x, t.angular.z = float(lin), float(ang)
        self.cmd.publish(m)

    def _topic_type(self, topic, known, default, wait=5.0):
        """message class of an existing topic (waits up to `wait` s for discovery), else `default`"""
        t0 = time.time()
        while time.time() - t0 < wait:
            for name, types in self.node.get_topic_names_and_types():
                if name == topic and types:
                    return next((known[t] for t in types if t in known), default)
            self._spin(0.1)
        return default

    @staticmethod
    def _yaw(q):
        """return the yaw angle from a quaternion"""
        return wrap(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def _scan_yaw(self, wait=5.0):
        """yaw of the scan frame in base_link from TF (0 if TF has none)"""
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformListener
        buf = Buffer()
        self._tf_listener = TransformListener(buf, self.node)
        t0 = time.time()
        while time.time() - t0 < wait:
            self._spin()
            try:
                tf = buf.lookup_transform('base_link', self.scan.header.frame_id, Time())
                return self._yaw(tf.transform.rotation)
            except Exception:
                pass
        print('No TF base_link <- scan frame: assuming the lidar faces forward')
        return 0.0

    def _odom_pose(self):
        """return the robot's current position and yaw angle from odometry"""
        p = self.odom.pose.pose
        return p.position.x, p.position.y, self._yaw(p.orientation)

    def _front_min(self, half_deg=15):
        """return the minimum distance in front of the robot within a given angle range"""
        s = self.scan
        best = float('inf')
        for k, r in enumerate(s.ranges):
            ang = wrap(s.angle_min + k * s.angle_increment + self.scan_yaw)   # angle in base_link
            if abs(ang) <= math.radians(half_deg) and s.range_min < r < s.range_max:
                best = min(best, r)
        return best

    def _state(self):
        """return the current state as an integer encoding of (i, j, h)"""
        for _ in range(6):
            self._spin()
        p = self.amcl.pose.pose
        cell = self.gm.pose_to_cell(p.position.x, p.position.y)
        if cell is None:
            cell = self.last[:2]
        h = int(round(self._yaw(p.orientation) / (math.pi / 2))) % 4
        self.last = (cell[0], cell[1], h)
        return self.gm.encode(*self.last)

    # -- movements
    def _forward(self):
        """move the robot forward one cell if possible, return True if successful, False otherwise"""
        i, j, h = self.last
        ni, nj = i + DIRS[h][0], j + DIRS[h][1]
        gm = self.gm
        if not (0 <= ni < gm.nr and 0 <= nj < gm.nc and gm.free[ni, nj]) or self._front_min() < 0.45:
            return False
        x0, y0, _ = self._odom_pose()
        t0 = time.time()
        while time.time() - t0 < 4 * gm.side_m / self.v:
            self._spin(0.02)
            x, y, _ = self._odom_pose()
            if math.hypot(x - x0, y - y0) >= gm.side_m or self._front_min() < 0.25:
                break
            self._drive(self.v)
        self._drive()
        return True

    def _turn(self, sign):
        """turn the robot 90 degrees left (sign=+1) or right (sign=-1)"""
        _, _, yaw0 = self._odom_pose()
        target = wrap(yaw0 + sign * math.pi / 2)
        t0 = time.time()
        while time.time() - t0 < 10:
            self._spin(0.02)
            err = wrap(target - self._odom_pose()[2])
            if abs(err) < 0.04:
                break
            self._drive(0.0, math.copysign(min(0.6, max(0.15, 1.5 * abs(err))), err))
        self._drive()

    # -- environment API
    def reset(self):
        """reset the environment and return the initial state"""
        i, j = random.choice(self.starts)
        k = random.randrange(4)
        x, y = self.gm.cell_center(i, j)
        if self.manual:
            input(f'Place the robot in cell {(i, j)} facing {HEAD[k]} and press Enter... ')
        else:
            g = self.PoseStamped()
            g.header.frame_id = 'map'
            g.header.stamp = self.nav.get_clock().now().to_msg()
            g.pose.position.x, g.pose.position.y = x, y
            g.pose.orientation.z, g.pose.orientation.w = math.sin(k * math.pi / 4), math.cos(k * math.pi / 4)
            self.nav.goToPose(g)
            while not self.nav.isTaskComplete():
                time.sleep(0.1)
        self.last = (i, j, k)
        self.t = 0
        return self._state()

    def step(self, a):
        """take action a and return the new state, reward, done, and reached"""
        r = -1
        if a == 0:
            if not self._forward():
                r = -5
        elif a == 1:
            self._turn(+1)
        elif a == 2:
            self._turn(-1)
        else:
            time.sleep(0.5)
        s = self._state()
        self.t += 1
        reached = self.last[:2] == self.goal
        if reached:
            r = 100
        return s, r, reached or self.t >= self.max_steps, reached


def train(env, n_states, episodes, alpha, gamma, eps0, eps_min, decay, Q=None):
    """train the Q-learning agent in the given environment and return the learned Q-table and training history"""
    Q = np.zeros((n_states, 4)) if Q is None else Q.copy()
    ret, steps, meanq, success = [], [], [], []
    eps = eps0
    for ep in range(episodes):
        s, done, G, n, ok = env.reset(), False, 0, 0, False
        while not done:
            if random.random() < eps:
                a = random.randrange(4)
            else:
                a = int(random.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r, done, reached = env.step(a)
            target = r if reached else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s, G, n, ok = s2, G + r, n + 1, reached
        eps = max(eps_min, eps * decay)
        ret.append(G); steps.append(n); success.append(ok); meanq.append(Q.max(axis=1).mean())
        print(f'ep {ep + 1:4d}  return {G:7.1f}  steps {n:3d}  goal {ok}  eps {eps:.2f}', flush=True)
    return Q, dict(ret=ret, steps=steps, meanq=meanq, success=success)


def print_policy(gm, Q, goal):
    """print the learned policy for each heading, showing the best action for each cell in the grid map"""
    for h in range(4):
        print(f'\nPolicy for heading {HEAD[h]} (row 0 = top of the map):')
        for i in range(gm.nr):
            row = ''
            for j in range(gm.nc):
                s = gm.encode(i, j, h)
                if (i, j) == goal:
                    row += ' G'
                elif not gm.free[i, j]:
                    row += ' #'
                elif not Q[s].any():
                    row += ' .'
                else:
                    row += ' ' + LETTER[int(np.argmax(Q[s]))]
            print(row)


def plot_history(hist, path):
    """plot the training history, including return per episode, mean Q-value, and success rate, and save the figure to the specified path"""
    w = max(1, min(50, len(hist['ret']) // 10))
    k = np.ones(w) / w
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(hist['ret'], alpha=.3); ax[0].plot(np.convolve(hist['ret'], k, 'valid'))
    ax[0].set(title='Return per episode', xlabel='episode')
    ax[1].plot(hist['meanq']); ax[1].set(title='Mean of max_a Q(s,a)', xlabel='episode')
    ax[2].plot(np.convolve(np.array(hist['success'], float), k, 'valid'))
    ax[2].set(title='Success rate', xlabel='episode', ylim=(-.05, 1.05))
    fig.tight_layout(); fig.savefig(path, dpi=150)


def main():
    """parse command-line arguments, set up the environment, train the Q-learning agent, and save the results"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--cells', type=int, default=5, help='cells along the longer side of the map')
    ap.add_argument('--goal', type=float, nargs=2, required=True, help='x y of the goal waypoint (map frame)')
    ap.add_argument('--env', choices=['sim', 'robot'], default='sim')
    ap.add_argument('--episodes', type=int, default=2000)
    ap.add_argument('--alpha', type=float, default=0.2)
    ap.add_argument('--gamma', type=float, default=0.95)
    ap.add_argument('--eps0', type=float, default=1.0)
    ap.add_argument('--eps-min', type=float, default=0.05)
    ap.add_argument('--decay', type=float, default=0.995)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--init', help='Q.npy to continue from (e.g. simulated training)')
    ap.add_argument('--manual-reset', action='store_true')
    ap.add_argument('--out', default='run')
    a = ap.parse_args()

    gm = GridMap(a.map, a.cells)
    goal = gm.pose_to_cell(*a.goal)
    assert goal is not None, 'goal is outside the grid'
    gm.free[goal] = True
    print(f'Grid {gm.nr}x{gm.nc}, cell = {gm.side_m:.2f} m, goal in cell {goal}')
    print('Free (1) / blocked (0) cells:\n', gm.free.astype(int))

    if a.env == 'sim':
        env = SimEnv(gm, goal, a.max_steps or 80)
    else:
        env = RobotEnv(gm, goal, a.max_steps or 40, manual_reset=a.manual_reset)

    Q0 = np.load(a.init) if a.init else None
    Q, hist = train(env, gm.n_states, a.episodes, a.alpha, a.gamma, a.eps0, a.eps_min, a.decay, Q0)
    np.save(f'{a.out}_Q.npy', Q)
    np.save(f'{a.out}_hist.npy', hist, allow_pickle=True)
    plot_history(hist, f'{a.out}_progress.png')
    print_policy(gm, Q, goal)


if __name__ == '__main__':
    main()