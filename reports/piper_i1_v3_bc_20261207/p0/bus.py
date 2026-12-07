"""Timestamped feedback and application-level movement limits for the execution guard."""
from collections import deque
import math

from pika_limits import PIKA_MAX_WIDTH_MM, PIKA_TRACKING_LIMIT_MM

NS = 1_000_000_000
JOINT = (0x2A5, 0x2A6, 0x2A7)
DRIVES = tuple(range(0x261, 0x267))
COMMANDS = {*range(0x150,0x160), *range(0x470,0x472)}

LIMITS = [(-154,154),(0,195),(-175,0),(-106,106),(-75,75),(-100,100)]


class State:
    def __init__(self, now):
        self.last_other = now
        self.last_seen = 0
        self.pending = []
        self.joints, self.widths = deque(maxlen=400), deque(maxlen=400)
        self.drives = {}
        self.status = None
        self.active = False
        self.passive_fingers = False

    def observation(self, stamp):
        return self.observation_sample(stamp)[0]

    def observation_sample(self, stamp):
        j=next((x for x in reversed(self.joints) if x[0]<=stamp),None)
        g=next((x for x in reversed(self.widths) if x[0]<=stamp),None)
        if j and g and stamp-min(j[1],g[0])<=60_000_000:
            return j[2]+[g[1]],dict(joint_first_ns=j[1],joint_last_ns=j[0],gripper_ns=g[0])
        return None,None

    def mode_ok(self):
        if not self.status: return False
        data = self.status[1]
        return data[:4] == bytes((1,0,1,0)) and data[6:8] == bytes(2)

    def ready(self, now, *, check_gripper_status=True):
        if now-self.last_other < NS:
            raise ValueError("有其他控制源，或独立接线观察时间不足 1 秒")
        if not self.status or not 0<=now-self.status[0]<=150_000_000:
            raise ValueError("缺少新鲜的从臂状态帧")
        if not self.mode_ok():
            raise ValueError("从臂未就绪，状态 0x"+self.status[1].hex()+"；请现场检查故障、控制模式和使能")
        if any(cid not in self.drives or self.drives[cid][1]!=0x40 or
               not 0<=now-self.drives[cid][0]<=500_000_000 for cid in DRIVES):
            raise ValueError("六轴驱动反馈未就绪，请现场核对使能和故障")
        allowed = (0,) if self.passive_fingers else ((0x40,) if self.active else (0,0x40))
        if self.observation(now) is None or (check_gripper_status and self.widths[-1][2] not in allowed):
            reason = ("从臂位置或夹爪使能反馈未就绪" if check_gripper_status else "从臂与夹爪开度反馈未同步")
            raise ValueError(reason)


B3_TRACKED_AXES = tuple(range(6))
B3_SLOWDOWN_START = math.radians(2)
B3_MIN_STEP_FACTOR = 0.5
JOINT_TRACKING_LIMIT = math.radians(5)


class TargetGuardFault(ValueError):
    def __init__(self, violations):
        self.violations = violations
        summary = []
        for v in violations:
            axis, unit = v["axis"], v["unit"]
            if v["tracking_exceeded"]:
                summary.append(f'{axis} 跟踪偏差 {v["gap"]:.2f}{unit}（限值 {v["tracking_limit"]:.2f}{unit}）')
            if v["range_exceeded"]:
                summary.append(f'{axis} 反馈 {v["measured"]:.2f}{unit} 超出保护范围')
        super().__init__("，".join(summary))


def bounded_target(prediction, measured, previous, dt, *, b3_tracking=False, reductions=None, supervised_close=False, arm_only=False, gripper_max_width_mm=PIKA_MAX_WIDTH_MM):
    if any(len(a)!=7 or not all(math.isfinite(v) for v in a) for a in (prediction,measured,previous)):
        raise ValueError("七维目标或反馈无效")
    limits=[(math.radians(lo),math.radians(hi)) for lo,hi in LIMITS]+[(0,gripper_max_width_mm)]
    if arm_only:
        if not 0 <= measured[6] <= gripper_max_width_mm:
            raise ValueError("Pika 实测开度超出绝对范围")
        limits = limits[:6]
    target=[]
    violations=[]
    for i, ((lo,hi),p,q,last) in enumerate(zip(limits,prediction,measured,previous)):
        tolerance = math.radians(1) if i<6 else 0
        tracking = JOINT_TRACKING_LIMIT if i<6 else PIKA_TRACKING_LIMIT_MM
        outside = not lo-tolerance <= q <= hi+tolerance
        gap = abs(q-last)
        supervised = i == 6 and supervised_close and 0 <= q - last <= 14
        if outside or (gap > tracking and not supervised):
            if not b3_tracking:
                raise ValueError("跟踪偏差或关节范围异常")
            factor = 180 / math.pi if i < 6 else 1
            violations.append(dict(axis=f"J{i+1}" if i < 6 else "夹爪", unit="°" if i < 6 else "mm",
                                   previous=last*factor, measured=q*factor, predicted=p*factor,
                                   gap=gap*factor, tracking_limit=tracking*factor, tracking_exceeded=gap>tracking,
                                   range_exceeded=outside, allowed_feedback=[(lo-tolerance)*factor,(hi+tolerance)*factor]))
            continue
        step=(math.radians(24) if i<6 else 35)*min(max(dt,0),.05)
        candidate = min(hi,max(lo, min(last+step,max(last-step,p))))
        delta = candidate - last
        if b3_tracking and i in B3_TRACKED_AXES and delta:
            lead = math.copysign(1.0, delta) * (last-q)
            if lead > B3_SLOWDOWN_START:
                scale = max(B3_MIN_STEP_FACTOR, (tracking-lead)/(tracking-B3_SLOWDOWN_START))
                candidate = max(lo, min(hi, last + scale * delta))
                if reductions is not None:
                    reductions.append(dict(axis=f"J{i+1}", lead_deg=math.degrees(lead), step_factor=scale))
        target.append(candidate)
    if violations:
        raise TargetGuardFault(violations)
    return target
