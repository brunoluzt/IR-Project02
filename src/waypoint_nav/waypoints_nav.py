#!/usr/bin/env python3
"""Tarefa 2a - visita 4 waypoints com Nav2 (NavigateToPose) no TurtleBot."""
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

# (x, y, yaw em graus) no frame "map" -> substituir pelos valores lidos no RViz
WAYPOINTS = [
    (0.0, 0.0, 0.0),    # 1
    (0.0, 0.0, 0.0),    # 2
    (0.0, 0.0, 0.0),    # 3
    (0.0, 0.0, 0.0),    # 4
]


def make_pose(nav, x, y, yaw_deg):
    yaw = math.radians(yaw_deg)
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.orientation.z = math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p


def main():
    rclpy.init()
    nav = BasicNavigator()

    # A pose inicial pode ser dada no RViz ("2D Pose Estimate") ou aqui:
    # nav.setInitialPose(make_pose(nav, x0, y0, yaw0))

    nav.waitUntilNav2Active()

    for i, (x, y, yaw) in enumerate(WAYPOINTS, start=1):
        goal = make_pose(nav, x, y, yaw)
        nav.get_logger().info(f'A ir para o waypoint {i}: ({x:.2f}, {y:.2f}, {yaw:.0f} deg)')
        t0 = time.time()
        nav.goToPose(goal)

        while not nav.isTaskComplete():
            fb = nav.getFeedback()
            if fb is not None:
                nav.get_logger().info(
                    f'  distancia restante: {fb.distance_remaining:.2f} m, '
                    f'recoveries: {fb.number_of_recoveries}', throttle_duration_sec=2.0)
            time.sleep(0.1)

        result = nav.getResult()
        dt = time.time() - t0
        if result == TaskResult.SUCCEEDED:
            nav.get_logger().info(f'Waypoint {i} atingido em {dt:.1f} s')
        elif result == TaskResult.CANCELED:
            nav.get_logger().warn('Navegacao cancelada')
            break
        else:
            nav.get_logger().error(f'Waypoint {i} falhou ({dt:.1f} s), a passar ao seguinte')

    nav.get_logger().info('Percurso terminado')
    nav.lifecycleShutdown()   # remover se quiseres manter o Nav2 ativo
    rclpy.shutdown()


if __name__ == '__main__':
    main()
