"""Attach the six-axis option to a staging copy of the existing console."""
from pathlib import Path
import json
import sys
root=Path(sys.argv[1])
key="B1-native-roi74-six-20261204"
def change(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
r=(root/"runner.py").read_text()
r=change(r,"PURE_KEY = ",f"NATIVE_SIX = '{key}'\nPURE_KEY = ")
r=change(r,"def load_policy(profile):","""def load_policy(profile):
    if profile.get("execution_mode")=="native_six":
        from native_six_policy import NativeSix
        return NativeSix(profile)""")
r=change(r,"bridge_pairs=(coupled_route or task == PURE_KEY)","bridge_pairs=(coupled_route or task in (PURE_KEY,NATIVE_SIX))")
r=change(r,"        self.checked_usb = self.pure or self.aligned_b1","""        self.six = bool(profile and profile.get("execution_mode")=="native_six")
        self.checked_usb = self.pure or self.aligned_b1""")
r=change(r,"        if self.pure:\n            from spatial_trial_guard", "        if self.pure or self.six:\n            from spatial_trial_guard")
r=change(r,"        if self.checked_usb:\n            try:\n                self.gripper.switch(True)", """        if self.six:
            self.state.active=True
            self.log(start_event)
            self.arm.start_joint_mode()
            return
        if self.checked_usb:
            try:
                self.gripper.switch(True)""")
r=change(r,"arm_only=self.aligned_b1)","arm_only=(self.aligned_b1 or self.six))\n                if self.six: target.append(measured[6])")
r=change(r,"            if self.pure:\n                row[\"ode_raw_target\"]","            if self.pure or self.six:\n                row[\"ode_raw_target\"]")
r=change(r,"                if self.pure:\n                    row[\"pika_write_sent\"]", """                if self.six:
                    row["pika_write_sent"]=False
                elif self.pure:
                    row["pika_write_sent"]""")
r=change(r,'if self.interrupted_send and (not self.aligned_b1 or goal is not None):','if self.interrupted_send and not self.six and (not self.aligned_b1 or goal is not None):')
r=change(r,"pika_target_mm=goal if self.aligned_b1 else target[6]", "pika_target_mm=None if self.six else (goal if self.aligned_b1 else target[6])")
r=change(r,"        if task == PURE_KEY:\n            from pure74_usb","""        if task == NATIVE_SIX:
            from passive_fingers import PassiveFingers
            gripper=PassiveFingers()
            clean.callback(gripper.close)
        elif task == PURE_KEY:
            from pure74_usb""")
r=change(r,"        state=State(now)","        state=State(now)\n        state.passive_fingers=(task==NATIVE_SIX)")
r=change(r,"        header[\"policy\"]=profile","""        if session.six:
            header.update(end_mode="stop",external_cartesian_correction=False,
                          gripper_transport={"transport":"O_RDONLY","mode":"disabled"},
                          gripper_control={"mode":"six_axes_only"},center_uv=[247,342])
        header["policy"]=profile""")
r=change(r,"B1_SMALL_GRIP, PURE_KEY) and not height_only","B1_SMALL_GRIP, PURE_KEY, NATIVE_SIX) and not height_only")
r=change(r,'                    gripper.switch(False)\n                    result += "；Pika 已反馈失能"','''                    if session.six:
                        result += "；Pika 只读，未发送夹爪指令"
                    else:
                        gripper.switch(False)
                        result += "；Pika 已反馈失能"''')
r=change(r,'                row["actuator_limit_delta"] = [v-p for v,p in zip(target, request)]','''                row["actuator_limit_delta"] = [v-p for v,p in zip(target[:6] if self.six else target, request)]
                if self.six:
                    row["arm_target_rad"] = target[:6]''')
r=change(r,'                            if session.pure:\n                                display["channels"]','''                            if session.six:
                                display["channels"] += "　纯六轴预演 · 夹爪失能只读"
                            if session.pure:
                                display["channels"]''')
r=change(r,'start_preview(cameras, capture_dir, clean)','start_preview(cameras, capture_dir, clean, center=(247,342) if task==NATIVE_SIX else None)')
(root/"runner.py").write_text(r)
bus=(root/"bus.py").read_text()
bus=change(bus,"        self.active = False","        self.active = False\n        self.passive_fingers = False")
bus=change(bus,'        if self.observation(now) is None or self.widths[-1][2] not in ((0x40,) if self.active else (0, 0x40)):','''        allowed = (0,) if self.passive_fingers else ((0x40,) if self.active else (0,0x40))
        if self.passive_fingers and self.widths and not 64<=self.widths[-1][1]<=68:
            raise ValueError("请现场将失能夹爪保持在约 66 mm")
        if self.observation(now) is None or self.widths[-1][2] not in allowed:''')
(root/"bus.py").write_text(bus)
c=(root/"capture.py").read_text()
c=change(c,"def start_preview(cameras, root, cleanup):","def start_preview(cameras, root, cleanup, center=None):")
c=change(c,"            staging = root/'preview.tmp.jpg'",'''            if center is not None:
                cv2.drawMarker(small[0],(round(center[0]/2),round(center[1]/2)),(255,0,255),cv2.MARKER_CROSS,10,1)
            staging = root/'preview.tmp.jpg\'''' )
c=change(c,'    model = cv2.cvtColor(np.concatenate(pixels, axis=1), cv2.COLOR_RGB2BGR)','    rgb = pixels if pixels.shape == (192,416,3) else np.concatenate(pixels, axis=1)\n    model = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)')
(root/"capture.py").write_text(c)
gui=(root/"desktop.py").read_text()
gui=change(gui,"        default=self.profiles['B1-pure-ode74-20261202']",f"        default=self.profiles['{key}']")
gui=change(gui,'        self.rows(None,None)\n        self.controls()','''        if self.profile.get("execution_mode")=="native_six":
            self.detail.set("六轴预演 · 夹爪仅读 · 15 秒 · 俯视十字为 (247,342)")
        self.rows(None,None)
        self.controls()''')
gui=change(gui,'review=idle,manual=idle)','review=idle,manual=idle and self.profile.get("execution_mode")!="native_six")')
(root/"desktop.py").write_text(gui)
p=json.loads((root/"profiles.json").read_bytes())
old=p['B1-pure-ode74-20261202']
p[key]=dict(old,version="原图 ROI · ImageNet74 · 纯六轴预演",execution_mode="native_six",duration=15.,
            dataset="offline_diagnostics/b1_native_roi_imagenet74_20261203/ode_cache",
            checkpoint="offline_diagnostics/b1_native_roi_imagenet74_20261203/run/epoch_50.pt",
            sha256="7b2fce40e834100b785d8372d0ffac89a4f16f19f21a0b761adce03926488ce3",
            adapter="native_six_policy.py",start_range=[*old["start_range"][:6],[64.,68.]])
(root/"profiles.json").write_text(json.dumps(p,indent=2,ensure_ascii=False)+"\n")
