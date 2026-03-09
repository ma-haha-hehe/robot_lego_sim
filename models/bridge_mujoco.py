#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse

from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

import mujoco
from mujoco import viewer
import numpy as np
from pathlib import Path
import threading
import time


ARM_JOINTS = [
    "panda_joint1", "panda_joint2", "panda_joint3",
    "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7"
]

HAND_JOINTS_CANDIDATES = [
    ("panda_finger_joint1", "panda_finger_joint2"),
    ("panda_finger_joint", "panda_finger_joint"),
]


def _duration_to_sec(d):
    return float(d.sec) + float(d.nanosec) * 1e-9


class TrajPlayer:
    """
    负责“按时间播放一条 joint trajectory”：
    - 你每个控制周期调用 sample(now) 得到目标关节角 target
    - 若已播完，则返回最后一个点，并标记 finished
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.active = False
        self.start_time = 0.0  # wall time seconds
        self.joint_names = []
        self.points = []
        self.finished = False

    def set_trajectory(self, joint_names, points):
        with self.lock:
            self.active = True
            self.finished = False
            self.start_time = time.time()
            self.joint_names = list(joint_names)
            # points: list of JointTrajectoryPoint
            self.points = list(points)

    def stop(self):
        with self.lock:
            self.active = False
            self.finished = True

    def sample(self, now_wall):
        """
        返回 (active, finished, t, positions_dict)
        positions_dict: {joint_name: pos}
        """
        with self.lock:
            if (not self.active) or (len(self.points) == 0):
                return (False, True, 0.0, {})

            t = now_wall - self.start_time

            # 找到当前应处于哪两个点之间
            # points 的 time_from_start 单调递增
            times = [_duration_to_sec(p.time_from_start) for p in self.points]

            if t >= times[-1]:
                # 已结束：锁定最后一个点
                last = self.points[-1]
                pos = last.positions
                self.finished = True
                # 不直接 active=False，给外面决定何时清
                return (True, True, t, {n: pos[i] for i, n in enumerate(self.joint_names) if i < len(pos)})

            # 找区间 [i, i+1]
            i = 0
            while i + 1 < len(times) and not (times[i] <= t <= times[i+1]):
                i += 1

            p0 = self.points[i]
            p1 = self.points[i+1]
            t0 = times[i]
            t1 = times[i+1]
            if t1 <= t0:
                alpha = 1.0
            else:
                alpha = (t - t0) / (t1 - t0)

            # 线性插值 positions（够用；你要更平滑可以用 velocities 做更复杂插值）
            pos0 = p0.positions
            pos1 = p1.positions
            out = {}
            for j, n in enumerate(self.joint_names):
                if j < len(pos0) and j < len(pos1):
                    out[n] = (1 - alpha) * float(pos0[j]) + alpha * float(pos1[j])
            return (True, False, t, out)


class MjBridge(Node):
    def __init__(self, xml_path: str):
        super().__init__("mj_bridge")

        # ============ 1) Load MuJoCo ============
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.get_logger().info(f"MuJoCo model loaded: {xml_path}")

        all_joints = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.get_logger().info(f"MuJoCo joints ({len(all_joints)}): {all_joints}")

        # viewer
        self.viewer = viewer.launch_passive(self.model, self.data)
        self.get_logger().info("MuJoCo viewer started (passive).")

        # ============ 2) detect hand joints ============
        self.hand_joints = self._detect_hand_joints(all_joints)
        if self.hand_joints:
            self.get_logger().info(f"Detected hand joints: {self.hand_joints}")
        else:
            self.get_logger().warn("No hand joints detected. Gripper won't move.")

        self.joints = ARM_JOINTS + (list(self.hand_joints) if self.hand_joints else [])
        self.qpos_id = [self.model.joint(name).qposadr[0] for name in self.joints]
        self.get_logger().info(f"Controlling joints: {self.joints}")

        # ============ 3) PD controller params ============
        self.target = np.array(self.data.qpos[self.qpos_id], dtype=np.float64)  # 初始化为当前姿态
        self.kp = 120.0
        self.kd = 2.0

        # ============ 4) /joint_states publisher ============
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)

        # ============ 5) Trajectory players ============
        self.arm_player = TrajPlayer()
        self.hand_player = TrajPlayer()

        # ============ 6) Action servers (MoveIt expects these) ============
        self.arm_action = ActionServer(
            self,
            FollowJointTrajectory,
            "/panda_arm_controller/follow_joint_trajectory",
            execute_callback=self.execute_arm,
            goal_callback=self.goal_cb_arm,
            cancel_callback=self.cancel_cb_arm,
        )

        self.hand_action = ActionServer(
            self,
            FollowJointTrajectory,
            "/panda_hand_controller/follow_joint_trajectory",
            execute_callback=self.execute_hand,
            goal_callback=self.goal_cb_hand,
            cancel_callback=self.cancel_cb_hand,
        )

        # ============ 7) control loop timer ============
        self.timer = self.create_timer(0.005, self.loop)  # 200 Hz

    def _detect_hand_joints(self, all_joints):
        for j1, j2 in HAND_JOINTS_CANDIDATES:
            if (j1 in all_joints) and (j2 in all_joints):
                return (j1, j2)
        return None

    # ---------- Action callbacks ----------
    def goal_cb_arm(self, goal_request):
        # 可做更多校验：joint_names 是否匹配 panda_arm 的关节
        return GoalResponse.ACCEPT

    def cancel_cb_arm(self, goal_handle):
        self.arm_player.stop()
        return CancelResponse.ACCEPT

    def goal_cb_hand(self, goal_request):
        return GoalResponse.ACCEPT

    def cancel_cb_hand(self, goal_handle):
        self.hand_player.stop()
        return CancelResponse.ACCEPT

    async def execute_arm(self, goal_handle):
        traj = goal_handle.request.trajectory
        self.get_logger().info(f"[ARM] Received trajectory with {len(traj.points)} points, joints={traj.joint_names}")

        # 启动轨迹播放
        self.arm_player.set_trajectory(traj.joint_names, traj.points)

        # 等待播完（按 time_from_start）
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                self.get_logger().warn("[ARM] Goal canceled.")
                result = FollowJointTrajectory.Result()
                result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                return result

            active, finished, t, _ = self.arm_player.sample(time.time())
            if finished:
                break
            time.sleep(0.01)

        goal_handle.succeed()
        self.get_logger().info("[ARM] Goal succeeded.")
        result = FollowJointTrajectory.Result()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    async def execute_hand(self, goal_handle):
        traj = goal_handle.request.trajectory
        self.get_logger().info(f"[HAND] Received trajectory with {len(traj.points)} points, joints={traj.joint_names}")

        self.hand_player.set_trajectory(traj.joint_names, traj.points)

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                self.get_logger().warn("[HAND] Goal canceled.")
                result = FollowJointTrajectory.Result()
                result.error_code = FollowJointTrajectory.Result.INVALID_GOAL
                return result

            active, finished, t, _ = self.hand_player.sample(time.time())
            if finished:
                break
            time.sleep(0.01)

        goal_handle.succeed()
        self.get_logger().info("[HAND] Goal succeeded.")
        result = FollowJointTrajectory.Result()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result

    # ---------- Main loop ----------
    def loop(self):
        if self.viewer is None or not self.viewer.is_running():
            self.get_logger().warn("Viewer closed, shutdown.")
            rclpy.shutdown()
            return

        # 1) 从播放器更新 target（arm + hand）
        now = time.time()

        active, finished, t, pos_dict = self.arm_player.sample(now)
        if active and len(pos_dict) > 0:
            for i, jn in enumerate(self.joints):
                if jn in pos_dict:
                    self.target[i] = pos_dict[jn]

        active, finished, t, pos_dict = self.hand_player.sample(now)
        if active and len(pos_dict) > 0:
            for i, jn in enumerate(self.joints):
                if jn in pos_dict:
                    self.target[i] = pos_dict[jn]

        # 2) 读当前 q/dq
        q = self.data.qpos[self.qpos_id].copy()
        dq = self.data.qvel[self.qpos_id].copy()

        # 3) PD torque
        tau = self.kp * (self.target - q) - self.kd * dq

        # 4) 写 ctrl（这里假设 actuator 顺序与你控制关节顺序一致或至少前 n 个能工作）
        n = min(len(self.data.ctrl), len(tau))
        self.data.ctrl[:n] = tau[:n]

        # 5) step + sync
        mujoco.mj_step(self.model, self.data)
        self.viewer.sync()

        # 6) publish /joint_states
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.joints
        js.position = self.data.qpos[self.qpos_id].tolist()
        js.velocity = self.data.qvel[self.qpos_id].tolist()
        self.pub_js.publish(js)


def main():
    rclpy.init()

    xml_path = str(Path(__file__).with_name("panda_minimal.xml"))
    node = MjBridge(xml_path)

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()