import threading
import time
import logging
from typing import Dict, Optional

import numpy as np
import math
import sys
from pathlib import Path
#sys.path.append(str(Path(__file__).parent.parent))
from deoxys.robot_interfaces.utils.state import RobotState
from deoxys.robot_interfaces.utils.utils import Rate, ActionType
from deoxys.robot_interfaces.grippers import make_gripper, GRIPPER_OPEN

logger = logging.getLogger("xarm_control")


class XArmRobot:
    def __init__(
        self,
        ip: str = "192.168.42.222",
        real: bool = True,
        use_gripper: bool = True,
        dof: int = 6,
        robot_mode = 6,
        control_frequency: float = 50.0,
        gripper_type: str = "xarm",
    ):
        logger.info(f"Connecting to robot at {ip}")
        self.real = real
        self.use_gripper = use_gripper

        self.dof = dof
        self.dof_arm = dof - 1 if use_gripper else dof
        self._control_frequency = control_frequency
        self._joint_speed = math.radians(90)
        self._joint_acc = math.radians(500)
        self._cmd_cnt = 0
        self.robot_mode = robot_mode
        self._limit_margin = math.radians(1.0)
        self._clamped = set()
        self._last_move_to = None
        self._stopped_reported = False

        if self.robot_mode == 6:
            self.max_delta = 0.1
        else:
            self.max_delta = 0.05

        if real:
            from xarm.wrapper import XArmAPI
            from xarm.core import XCONF

            try:
                self.robot = XArmAPI(ip, is_radian=True)
            except Exception as e:
                logger.error(f"Cannot connect to the xArm at {ip} ({e}). Check the arm is powered on and that "
                             f"its IP matches the xArm controller IP in the launcher's Settings")
                raise SystemExit(1)
            logger.info(f"Connected to xArm {self.robot.sn} (xArm{self.robot.axis}, firmware "
                        f"{self.robot.version}) at {ip}")
            self.robot_config = XCONF()
            self.device_type = (
                int("{}1305".format(self.robot.axis))
                if self.robot.sn
                and 1305 <= int(self.robot.sn[2:6]) < 8500
                else self.robot.device_type
            )
            self.joint_limit = (
                self.robot_config.Robot.JOINT_LIMITS
                .get(self.robot.axis)
                .get(self.device_type, [])
            )
        else:
            self.robot = None
            self.joint_limit = []

        self._clear_error_states()

        self._gripper_obj = None
        if use_gripper:
            self._gripper_obj = make_gripper(gripper_type, robot_api=self.robot)
            if real:
                self._gripper_obj.connect()
                self._gripper_obj.set_position(GRIPPER_OPEN, wait=True)

        self.last_state_lock = threading.Lock()
        self.target_command_lock = threading.Lock()

        self.target_command = {
            "joints": np.array([0.0, -1.92492, -0.39460, 0.0, 1.51, -0.00435][:self.dof_arm]),
            "gripper": GRIPPER_OPEN,
            "action_type": ActionType.delta,
        }

        self.last_state = self._update_last_state()
        self.running = True
        self.command_thread = None

        if real:
            self.command_thread = threading.Thread(target=self.run, daemon=True)
            self.command_thread.start()

    def num_dofs(self) -> int:
        return self.dof

    def get_state(self) -> RobotState:
        with self.last_state_lock:
            return self.last_state

    def get_joint_state(self) -> np.ndarray:
        state = self.get_state()
        if self.use_gripper:
            return np.concatenate([state.joints(), np.array([state.gripper_pos()])])
        return state.joints()

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        if len(joint_state) == self.dof_arm:
            self.set_command(joint_state, None)
        elif len(joint_state) == self.dof:
            self.set_command(joint_state[: self.dof_arm], joint_state[self.dof_arm])
        else:
            raise ValueError(
                f"Invalid joint state length {len(joint_state)}: expected {self.dof_arm} or {self.dof}."
            )

    def set_command(self, joints: np.ndarray, gripper: Optional[float] = None, action_type = ActionType.delta) -> None:
        with self.target_command_lock:
            self.target_command = {"joints": np.array(joints), "gripper": gripper, "action_type": action_type}

    def stop(self) -> None:
        self.running = False

    def get_observations(self) -> Dict[str, np.ndarray]:
        state = self.get_state()
        pos_quat = np.concatenate([state.cartesian_pos(), state.quat()])
        joints = self.get_joint_state()

        velocities = getattr(state, 'velocities', lambda: np.zeros_like(joints))()

        return {
            "joint_positions": joints,
            "joint_velocities": velocities,
            "ee_pos_quat": pos_quat,
            "gripper_position": np.array([state.gripper_pos()]),
        }

    def run(self) -> None:
        rate = Rate(duration=1 / self._control_frequency)
        step_times = []
        count = 0

        self._set_mode(0)
        self._set_position(self.target_command["joints"])
        self._set_mode(self.robot_mode)

        while self.running:
            s_t = time.time()

            current_state = self._update_last_state()
            with self.last_state_lock:
                self.last_state = current_state

            with self.target_command_lock:
                target_joints = self.target_command["joints"]
                gripper_command = self.target_command["gripper"]
                action_type = self.target_command["action_type"]

            self._check_stopped()

            if action_type == ActionType.delta:
                self._last_move_to = None
                joint_delta = target_joints - current_state.joints()
                norm = np.linalg.norm(joint_delta)
                delta = joint_delta / norm * self.max_delta if norm > self.max_delta else joint_delta

                if not np.all(delta == 0):
                    self._set_delta_position(current_state.joints() + delta)
            elif self._last_move_to is None or not np.allclose(target_joints, self._last_move_to):
                if self._set_position(target_joints) == 0:
                    self._last_move_to = np.array(target_joints)

            if self.use_gripper and gripper_command is not None:
                self._gripper_obj.set_position(gripper_command, wait=False)

            rate.sleep()

            step_times.append(time.time() - s_t)
            count += 1
            if count % 1000 == 0:
                freq = 1 / np.mean(step_times)
                logger.warning(f"Control loop frequency — mean: {freq:10.3f} Hz")
                step_times = []

    def _clear_error_states(self) -> None:
        """Called during setup or safe initialization."""
        if self.robot is None:
            return
        self.robot.clean_error()
        self.robot.clean_warn()
        self.robot.motion_enable(True)
        time.sleep(1)
        self.robot.set_mode(self.robot_mode)
        time.sleep(1)
        self.robot.set_collision_sensitivity(0)
        time.sleep(1)
        self.robot.set_state(state=0)
        time.sleep(1)

    def _handle_runtime_error(self) -> None:
        """Non-blocking error clear optimized for the real-time background thread."""
        if self.robot is None:
            return
        logger.warning(f"Attempting hot-reset of xArm error flags (error code {self.robot.error_code}, "
                       f"warning code {self.robot.warn_code}, mode {self.robot.mode}, state {self.robot.state})...")
        self.robot.clean_error()
        self.robot.clean_warn()
        self.robot.motion_enable(True)
        # An error drops the arm to mode 0
        self.robot.set_mode(self.robot_mode)
        self.robot.set_state(state=0)
        self._cmd_cnt = 0  # ease back in: the first command after the reset is a slow, waited move
        self._stopped_reported = False

    def _check_stopped(self) -> None:
        if self.robot is None or self.robot.error_code != 0:
            return
        stopped = self.robot.state == 4 or self.robot.mode != self.robot_mode
        if stopped and not self._stopped_reported:
            logger.error(f"xArm is stopped or in the wrong mode (state {self.robot.state}, mode {self.robot.mode}, "
                         f"no error code) and ignores commands: restart the xArm controller to re-enable it")
        self._stopped_reported = stopped

    def _within_limits(self, joints: np.ndarray) -> np.ndarray:
        joints = np.array(joints, dtype=np.float64)
        for i, (lower, upper) in enumerate(self.joint_limit[: len(joints)]):
            held = np.clip(joints[i], lower + self._limit_margin, upper - self._limit_margin)
            if held != joints[i]:
                if i not in self._clamped:
                    logger.warning(f"J{i + 1} held at its limit ({math.degrees(held):.1f} deg): the target "
                                   f"({math.degrees(joints[i]):.1f} deg) is out of range")
                    self._clamped.add(i)
                joints[i] = held
            else:
                self._clamped.discard(i)
        return joints

    def _set_mode(self, mode) -> None:
        if self.robot is None:
            return
        print(f'setting mode to {mode}')
        self.robot.motion_enable(True)
        time.sleep(1)
        self.robot.set_mode(mode)
        time.sleep(1)
        self.robot.set_state(state=0)
        time.sleep(1)

    def _update_last_state(self) -> RobotState:
        if self.robot is None:
            return RobotState(
                x=0.0, y=0.0, z=0.0, gripper=0.0,
                joints_list=(0.0,) * self.dof_arm,
                aa=np.zeros(3),
            )

        gripper_pos = self._gripper_obj.get_position() if self.use_gripper else 0.0

        code, servo_angle = self.robot.get_servo_angle(is_radian=True)
        if code != 0:
            logger.error(f"get_servo_angle() error code {code}")
            self._handle_runtime_error()
            code, servo_angle = self.robot.get_servo_angle(is_radian=True)

        servo_angle = servo_angle[: self.dof_arm] if code == 0 else [0.0] * self.dof_arm

        code, cart_pos = self.robot.get_position_aa(is_radian=True)
        if code != 0:
            logger.error(f"get_position_aa() error code {code}")
            self._handle_runtime_error()
            code, cart_pos = self.robot.get_position_aa(is_radian=True)

        if code == 0:
            cart_pos = np.array(cart_pos)
            aa = cart_pos[3:]
            cart_pos[:3] /= 1000  # mm → m
        else:
            cart_pos = np.zeros(6)
            aa = np.zeros(3)

        return RobotState.from_robot(cart_pos, servo_angle, gripper_pos, aa)

    def _set_delta_position(self, joints: np.ndarray) -> None:
        if self.robot is None:
            return

        joints = self._within_limits(joints)
        wait_ = True if self._cmd_cnt == 0 else False
        if self.robot_mode == 6:
            jnt_spd = 0.2 if self._cmd_cnt < 20 else self._joint_speed
            ret = self.robot.set_servo_angle(angle=joints, speed=jnt_spd, mvacc=self._joint_acc, is_radian=True, wait=wait_)
        elif self.robot_mode == 1:
            ret = self.robot.set_servo_angle_j(joints, wait=False, is_radian=True)
        if self._cmd_cnt < 99999:
            self._cmd_cnt += 1
        if ret in [1, 9]:
            logger.error(f"set_servo_angle_j hardware error status: {ret}")
            self._handle_runtime_error()

    def _set_position(self, joints: np.ndarray) -> int:
        vel = 0.3
        if self.robot is None:
            return 0
        ret = self.robot.set_servo_angle(angle=self._within_limits(joints), speed=vel, wait=True, is_radian=True)
        if ret in [1, 9]:
            logger.error(f"set_servo_angle hardware error status: {ret}")
            self._handle_runtime_error()
        return ret
