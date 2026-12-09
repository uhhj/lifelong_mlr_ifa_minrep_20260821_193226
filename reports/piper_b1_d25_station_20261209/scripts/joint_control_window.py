from scripts.speed_config import MOTION_SPEED_PERCENT
from scripts.i1_start_pose import I1_START_MDEG
from scripts.b1_start_pose import B1_DENSE_START_MDEG
#!/usr/bin/env python3
# -*- coding:utf8 -*-
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QSlider, QLabel, QPushButton, QGridLayout
from PyQt5.QtCore import QSignalBlocker, QTimer, Qt
import math
import time
import random
from functools import partial

COMMAND_INTERVAL_MS = 40
MAX_STEP_MDEG = 500
MAX_LEAD_MDEG = 1500
FEEDBACK_MAX_AGE_S = 0.20

class JointControlWindow(QWidget):
    def __init__(self, piper):
        super().__init__()

        self.piper = piper
        self.target = self.sent = None
        self.timer = QTimer(self)
        self.timer.setInterval(COMMAND_INTERVAL_MS)
        self.timer.timeout.connect(self.control_arm)
        self.setWindowTitle("Joint Control - LOW SPEED 1%")
        self.setGeometry(350, 300, 200, 400)

        # 创建主垂直布局
        self.layout = QGridLayout()

        # 关节角度范围（单位：弧度）
        self.joint_ranges = [
            (-2.618, 2.618),  # Joint 1
            (0, 3.14),  # Joint 2
            (-2.697, 0),  # Joint 3
            (-1.832, 1.832),  # Joint 4
            (-1.22, 1.22),  # Joint 5
            (-2.0944, 2.0944),  # Joint 6
        ]
        self.joint_ranges_random = [
            (-0.3, 0.3),  # Joint 1
            (0, 0.5),  # Joint 2
            (-0.5, 0),  # Joint 3
            (-0.5, 0.5),  # Joint 4
            (-0.5, 0.5),  # Joint 5
            (-0.5, 0.5),  # Joint 6
        ]
        self.sliders = []
        self.labels = []
        self.value_labels = []

        # 使用网格布局
        self.grid_layout = QGridLayout()

        for i, (min_angle, max_angle) in enumerate(self.joint_ranges):
            # 创建实时值标签
            value_label = QLabel(f"Joint {i+1}: 0.000 rad", self)
            self.value_labels.append(value_label)

            # 创建最小值标签
            min_label = QLabel(f"{min_angle:.3f}", self)

            # 创建滑块
            slider = QSlider(Qt.Horizontal, self)
            slider.setRange(int(min_angle * 1000), int(max_angle * 1000))  # 转换为整数
            slider.setValue(0)  # 初始值设为 0
            slider.setSingleStep(10)  # 每次调整 0.01rad
            slider.valueChanged.connect(partial(self.update_joint_value, i))
            self.sliders.append(slider)

            # 创建最大值标签
            max_label = QLabel(f"{max_angle:.3f}", self)

            # 创建零点设置按钮
            # set_zero_button = QPushButton("Set Zero", self)
            # joint_num = int(i+1)
            # set_zero_button.clicked.connect(partial(self.set_zero, joint_num))

            # 将控件添加到网格布局
            self.grid_layout.addWidget(value_label, i * 3, 0, 1, 3)  # 实时值标签放置在上方
            self.grid_layout.addWidget(min_label, i * 3 + 1, 0)  # 最小值标签
            self.grid_layout.addWidget(slider, i * 3 + 1, 1)  # 滑块
            self.grid_layout.addWidget(max_label, i * 3 + 1, 2)  # 最大值标签
            # self.grid_layout.addWidget(set_zero_button, i * 3 + 1, 2)

        # 创建按钮布局
        button_layout = QGridLayout()

        # 回零按钮
        self.center_button = QPushButton("Center (1%)", self)
        self.center_button.clicked.connect(self.center_arm)
        button_layout.addWidget(self.center_button, 0, 0)

        # 随机按钮
        self.random_button = QPushButton("Random", self)
        self.random_button.clicked.connect(self.randomize_arm)
        button_layout.addWidget(self.random_button, 1, 0)

        self.i1_start_button = QPushButton("I1 示范起姿 (1%)", self)
        self.i1_start_button.clicked.connect(self.move_to_i1_start)
        button_layout.addWidget(self.i1_start_button, 2, 0)

        self.b1_start_button = QPushButton("B1 密集起姿复位 (1%)", self)
        self.b1_start_button.clicked.connect(self.move_to_b1_start)
        button_layout.addWidget(self.b1_start_button, 3, 0)

        # 将按钮布局添加到主布局的底部
        self.layout.addLayout(self.grid_layout, 0, 0)
        self.layout.addLayout(button_layout, 1, 0)  # 放在底部

        self.motion_status = QLabel(self)
        self.motion_status.setWordWrap(True)
        self.layout.addWidget(self.motion_status, 7, 0, 1, 3)
        self.setLayout(self.layout)

    # 设置零点
    def set_zero(self, joint_num):
        self.piper.JointConfig(joint_num, 0, 0xAE, 500, 0)
        self.piper.DisableArm(joint_num, 0x01)
        time.sleep(0.5)
        self.piper.JointConfig(joint_num, 0xAE, 0xAE, 500, 0)

    def feedback(self):
        joints = self.piper.GetArmJointMsgs()
        drives = self.piper.GetArmLowSpdInfoMsgs()
        now = time.time()
        if not all(0 <= now - report.time_stamp <= FEEDBACK_MAX_AGE_S for report in (joints, drives)):
            raise ValueError("六轴反馈过期。CAN 反馈恢复后再调节。")
        if any(getattr(drives, f"motor_{i}").foc_status_code != 0x40 for i in range(1, 7)):
            raise ValueError("六轴未全部使能或驱动有故障。状态恢复后再调节。")
        return [getattr(joints.joint_state, f"joint_{i}") for i in range(1, 7)]

    def discard_pending(self):
        self.timer.stop()
        self.sent = self.target = None
        self.motion_status.setText("已清除待发目标，下次调节时重新同步六轴角度。")

    def set_controls_available(self, enabled):
        if self.isEnabled() and not enabled:
            self.discard_pending()
        self.setEnabled(enabled)

    def sync_feedback(self, edited_axis=None):
        try:
            measured = self.feedback()
        except (OSError, RuntimeError, ValueError) as exc:
            self.set_motion_error(exc)
            return False
        self.timer.stop()
        self.sent = measured
        self.target = measured.copy()
        for i, measured_angle in enumerate(measured):
            if i == edited_axis:
                continue
            # Clamp the widget without changing the measured starting target.
            self.show_joint_angle(i, measured_angle)
        self.motion_status.setText("已同步六轴角度，拖动后按原 1% 速度下发。")
        return True

    def show_joint_angle(self, axis, angle_mdeg):
        slider = self.sliders[axis]
        value = round(math.radians(angle_mdeg / 1000) * 1000)
        blocked = QSignalBlocker(slider)
        slider.setValue(value)
        del blocked
        radians = math.radians(angle_mdeg / 1000)
        label = f"Joint {axis+1}: {radians:.3f} rad"
        if value != slider.value():
            label += f"（{angle_mdeg / 1000:.3f}°，超出滑块显示范围）"
        self.value_labels[axis].setText(label)

    def set_motion_error(self, error):
        self.discard_pending()
        self.motion_status.setText(str(error))

    def showEvent(self, event):
        super().showEvent(event)
        if self.isEnabled():
            self.sync_feedback()

    def hideEvent(self, event):
        self.discard_pending()
        super().hideEvent(event)

    def update_joint_value(self, axis, value):
        self.value_labels[axis].setText(f"Joint {axis+1}: {value / 1000:.3f} rad")
        if not self.isEnabled():
            return
        if self.target is None and not self.sync_feedback(edited_axis=axis):
            return
        self.target[axis] = round(math.degrees(value / 1000) * 1000)
        if not self.timer.isActive():
            self.timer.start()

    @staticmethod
    def next_joint_target(goal, previous, measured):
        if goal > previous:
            return max(previous, min(goal, previous + MAX_STEP_MDEG, measured + MAX_LEAD_MDEG))
        return min(previous, max(goal, previous - MAX_STEP_MDEG, measured - MAX_LEAD_MDEG))

    def control_arm(self):
        if self.sent is None or not self.isVisible() or not self.isEnabled() or self.target == self.sent:
            self.timer.stop()
            return
        try:
            measured = self.feedback()
            target = [self.next_joint_target(goal, prior, actual)
                      for goal, prior, actual in zip(self.target, self.sent, measured)]
            if target == self.sent:
                return
            self.piper.MotionCtrl_2(0x01, 0x01, MOTION_SPEED_PERCENT, 0x00)
            self.piper.JointCtrl(*target)
        except (OSError, RuntimeError, ValueError) as exc:
            self.set_motion_error(exc)
            return
        self.sent = target
        if self.target == self.sent:
            self.timer.stop()

    def move_to_i1_start(self):
        self.move_to_start(I1_START_MDEG, "I1 示范起姿")

    def move_to_b1_start(self):
        self.move_to_start(B1_DENSE_START_MDEG, "B1 密集起姿")

    def move_to_start(self, joints_mdeg, name):
        if not self.sync_feedback():
            return
        self.target = list(joints_mdeg)
        for axis, angle_mdeg in enumerate(self.target):
            self.show_joint_angle(axis, angle_mdeg)
        if self.target == self.sent:
            self.motion_status.setText(f"当前六轴角度已在 {name}。")
            return
        self.motion_status.setText(f"已选择 {name}，以 1% 速度发送六轴目标。")
        self.timer.start()

    def center_arm(self):
        if self.target is None and not self.sync_feedback():
            return
        for i, slider in enumerate(self.sliders):
            if slider.value() == 0:
                self.update_joint_value(i, 0)
            else:
                slider.setValue(0)

    def randomize_arm(self):
        if self.target is None and not self.sync_feedback():
            return
        for i, slider in enumerate(self.sliders):
            min_angle, max_angle = self.joint_ranges_random[i]
            random_value = random.randint(int(min_angle * 1000), int(max_angle * 1000))
            slider.setValue(random_value)
