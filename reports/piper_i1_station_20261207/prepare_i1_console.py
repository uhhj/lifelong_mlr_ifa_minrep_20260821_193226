"""Add the I1 route to a staged copy of the current PiPER console."""

import argparse
from pathlib import Path


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one station anchor: {old[:100]!r}')
    return text.replace(old, new, 1)


def patch_bus(raw):
    return replace(raw,
        'reductions=None, supervised_close=False, arm_only=False):',
        'reductions=None, supervised_close=False, arm_only=False, gripper_max_width_mm=PIKA_MAX_WIDTH_MM):'
    ).replace('[(0,PIKA_MAX_WIDTH_MM)]', '[(0,gripper_max_width_mm)]').replace(
        '0 <= measured[6] <= PIKA_MAX_WIDTH_MM', '0 <= measured[6] <= gripper_max_width_mm')


def patch_runner(raw):
    raw = replace(raw, 'def load_policy(profile):\n', '''def next_i1_pair(cameras, previous, last):
    now = time.monotonic_ns()
    if last:
        sequential = [next((f for f in cam.frames() if f['sequence'] == seq+1), None)
                      for cam, seq in zip(cameras, previous)]
        if all(sequential):
            times = [f['host_monotonic_ns'] for f in sequential]
            if (max(times)-min(times) <= 20_000_000 and 0 < max(times)-last <= 50_000_000
                    and 0 <= now-max(times) <= FRESH_NS):
                return tuple(sequential)
        if now-last <= 50_000_000:
            return None
    return next_pair(cameras, previous)


def load_policy(profile):
    if profile.get('execution_mode') == 'i1_native_can':
        from i1_policy import I1Predictor
        return I1Predictor(profile)
''')
    raw = replace(raw, 'bridge_pairs=(coupled_route or task in (PURE_KEY,NATIVE_SIX)))',
                  "bridge_pairs=(coupled_route or task in (PURE_KEY,NATIVE_SIX)),\n                   i1_native=PROFILES[task].get('execution_mode')=='i1_native_can')")
    raw = replace(raw, '*, bridge_pairs=False):', '*, bridge_pairs=False, i1_native=False):')
    raw = replace(raw, '        pair=next_pair(cameras,previous,bridge=(last,time.monotonic_ns()) if bridge_pairs else None)',
                  '''        pair = (next_i1_pair(cameras, previous, last) if i1_native else
                next_pair(cameras,previous,bridge=(last,time.monotonic_ns()) if bridge_pairs else None))''')
    raw = replace(raw, '''        if q is None:
            model.history.clear()
            continue
        if stamp-last>70_000_000: model.history.clear()
''', '''        if q is None:
            if i1_native:
                model.reset_history()
            else:
                model.history.clear()
            continue
        if i1_native:
            query['camera_sequences'] = previous
        elif stamp-last>70_000_000:
            model.history.clear()
''')
    start, end = raw.index('class Session:'), raw.index('def wait_for_preview_can(')
    section = raw[start:end]
    section = section.replace('bounded_target(', 'self.bound_target(')
    section = replace(section, '        self.gripper = None\n', '''        self.gripper = None
        self.native_i1 = bool(profile and profile.get('execution_mode') == 'i1_native_can')
        self.bound_target = bounded_target
        if self.native_i1:
            from i1_native_can import bounded_i1_target
            self.bound_target = bounded_i1_target
''')
    section = replace(section, '''        start_event=dict(event="start",mono_ns=now,initial=self.previous)
        if self.six:
''', '''        start_event=dict(event="start",mono_ns=now,initial=self.previous)
        if self.native_i1:
            self.state.active = True
            self.log(start_event)
            self.arm.start_joint_mode()
            return
        if self.six:
''')
    section = replace(section, '''            if self.pure or self.six:
                row["ode_raw_target"]''', '''            if self.pure or self.six or self.native_i1:
                row["ode_raw_target"]''')
    section = replace(section, '''                else:
                    self.gripper.command(target[6])
                if self.interrupted_send and not self.six and (not self.aligned_b1 or goal is not None):''', '''                elif not self.native_i1:
                    self.gripper.command(target[6])
                if self.interrupted_send and not self.native_i1 and not self.six and (not self.aligned_b1 or goal is not None):''')
    section = replace(section, '''            row.update(mode="execute",sent=target,measured_at_send=measured,pika_target_mm=goal if self.six or self.aligned_b1 else target[6])''', '''            row.update(mode="execute",sent=target,measured_at_send=measured)
            if self.native_i1:
                row['native_can_target_mm'] = target[6]
            else:
                row['pika_target_mm'] = goal if self.six or self.aligned_b1 else target[6]''')
    raw = raw[:start] + section + raw[end:]
    raw = replace(raw, '''    physical_binary17 = task == NATIVE_SIX and profile.get("physical_binary17") is True''', '''    native_i1 = profile.get('execution_mode') == 'i1_native_can'
    if native_i1 and (profile['task'] != 'I1' or profile['family'] != 'ODE'
                      or evidence.get('native_can_offline_verified') is not True):
        raise ValueError('I1 原生 CAN 版本尚未完成离线回放核验')
    physical_binary17 = task == NATIVE_SIX and profile.get("physical_binary17") is True''')
    raw = replace(raw, '''        arm=AgileXArm("can0")
        clean.callback(arm.close)
        if gripper is None:
            from pika_usb import PikaUSB
            gripper = PikaUSB()
            clean.callback(gripper.close)
        now=time.monotonic_ns()
        state=State(now)
''', '''        if native_i1:
            from i1_native_can import I1CanArm, I1CanState
            arm = I1CanArm('can0')
            state_type = I1CanState
        else:
            arm = AgileXArm('can0')
            state_type = State
        clean.callback(arm.close)
        if gripper is None and not native_i1:
            from pika_usb import PikaUSB
            gripper = PikaUSB()
            clean.callback(gripper.close)
        now=time.monotonic_ns()
        state=state_type(now)
''')
    raw = replace(raw, '        header["policy"]=profile', '''        if native_i1:
            header.update(end_mode='stop', gripper_transport={'device': 'PiPER native', 'transport': 'CAN', 'width_unit': 'mm'},
                          gripper_control={'mode': 'ode_stream_mm', 'startup': 'onsite_enabled_feedback'})
        header["policy"]=profile''')
    raw = replace(raw, 'and not height_only\n        last_display=0', 'and not height_only\n        show_b1_start_pose = show_b1_start_pose or native_i1\n        last_display=0')
    raw = replace(raw, '''                arm.drain(state)
                gripper.drain(state)
                now=time.monotonic_ns()
''', '''                arm.drain(state)
                if gripper is not None:
                    gripper.drain(state)
                now=time.monotonic_ns()
''')
    raw = replace(raw, '''                            reason += f"　六轴 CAN {'在线' if recent_joint else '等待'} / 夹爪 USB {'在线' if recent_usb else '等待'}"''', '''                            grip_link = '原生 CAN' if native_i1 else 'USB'
                            reason += f"　六轴 CAN {'在线' if recent_joint else '等待'} / 夹爪 {grip_link} {'在线' if recent_usb else '等待'}"''')
    raw = replace(raw, '''                                + " / " + ("夹爪 Pika USB 在线" if state.widths and now-state.widths[-1][0] <= 60_000_000 else "夹爪 Pika USB 等待反馈")''', '''                                + " / " + ('夹爪原生 CAN' if native_i1 else '夹爪 Pika USB')
                                + (' 在线' if state.widths and now-state.widths[-1][0] <= 60_000_000 else ' 等待反馈')''')
    raw = replace(raw, '''                    else:
                        gripper.switch(False)
                        result += "；Pika 已反馈失能"''', '''                    elif not native_i1:
                        gripper.switch(False)
                        result += "；Pika 已反馈失能"''')
    return raw


def patch_desktop(raw):
    raw = replace(raw, '''        if self.profile.get("physical_binary17") is True:
            self.detail.set''', '''        if self.profile.get('execution_mode') == 'i1_native_can':
            self.detail.set(f"六轴和原生夹爪 CAN · 连续开度 · {self.profile['duration']:.1f} 秒 · EMA {self.profile['sha256'][:12]}")
        elif self.profile.get("physical_binary17") is True:
            self.detail.set''')
    return replace(raw, 'manual=idle and self.profile.get("execution_mode")!="native_six"',
                   'manual=idle and self.profile.get("execution_mode") not in ("native_six", "i1_native_can")')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    args.stage.mkdir(exist_ok=True)
    for name, patch in (('runner.py', patch_runner), ('bus.py', patch_bus), ('desktop.py', patch_desktop)):
        src = patch((args.original/name).read_text(encoding='utf-8'))
        compile(src, name, 'exec')
        (args.stage/name).write_bytes(src.encode())


if __name__ == '__main__':
    main()
