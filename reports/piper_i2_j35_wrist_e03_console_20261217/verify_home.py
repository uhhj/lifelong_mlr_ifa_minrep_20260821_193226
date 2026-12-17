"""Exercise the I2 and existing presets with Qt, simulated feedback and in-memory SDK frames."""
import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'diagnostics/b1_d25_joint_preset_bgo3y0q1'))
from verify_b1_gui import SimulatedArm
from verify_recorded_start import OfflineEncoder
from PyQt5.QtWidgets import QApplication


def verify(scripts, manual, selection):
    sys.path.insert(0, str(manual))
    namespace = ModuleType("scripts")
    namespace.__path__ = list(dict.fromkeys(map(str, (scripts, manual / "scripts"))))
    sys.modules["scripts"] = namespace
    ui = importlib.import_module("scripts.joint_control_window")
    assert Path(ui.__file__).resolve() == (scripts / "joint_control_window.py").resolve()
    recorded = selection["selected"]
    assert tuple(recorded["target_mdeg"]) == ui.I2_DENSE_START_MDEG
    app = QApplication([])
    drive = SimulatedArm(ui.I1_START_MDEG)
    window = ui.JointControlWindow(drive)
    window.show()
    app.processEvents()
    assert window.center_button.isVisible() and window.random_button.isVisible()
    assert window.timer.interval() == 40 and ui.MOTION_SPEED_PERCENT == 1
    assert not window.timer.isActive() and not drive.calls

    presets = [
        ("I1", window.i1_start_button, ui.I1_START_MDEG),
        ("B1", window.b1_start_button, ui.B1_DENSE_START_MDEG),
        ("B3", window.b3_start_button, ui.B3_DENSE_START_MDEG),
        ("I2", window.i2_start_button, ui.I2_DENSE_START_MDEG),
    ]
    button_results = {}
    encoder = OfflineEncoder()
    for label, button, target in presets:
        assert button.isVisible() and button.isEnabled() and label in button.text()
        offset = (2100, -3400, 110, -123, -35, 499)
        drive.joints = [pos + delta for pos, delta in zip(target, offset)]
        last_call = len(drive.calls)
        button.click()
        assert window.target == list(target) and window.timer.isActive()
        assert label in window.motion_status.text() and len(drive.calls) == last_call
        for _ in range(10):
            if not window.timer.isActive():
                break
            window.control_arm()
        assert not window.timer.isActive() and window.sent == drive.joints == list(target)
        assert drive.calls[-1] == ("joints", target)
        button_results[label] = {
            "label": button.text(),
            "final_mdeg": target,
            "ticks": (len(drive.calls) - last_call) // 2,
        }
        last_call = len(drive.calls)
        button.click()
        assert not window.timer.isActive() and len(drive.calls) == last_call

    encoder.JointCtrl(*drive.calls[-1][1])
    frames = encoder._arm_can.frames
    assert [can_id for can_id, _ in frames] == [0x155, 0x156, 0x157]
    digest = hashlib.sha256(b"".join(bytes.fromhex(payload) for _, payload in frames)).hexdigest()
    assert digest == recorded["source_joint_payload_sha256"]
    drive.age = 1.0
    window.i2_start_button.click()
    assert window.target is None and not window.timer.isActive() and len(drive.calls) == last_call
    window.close()
    return {
        "button_results": button_results,
        "existing_speed_percent": ui.MOTION_SPEED_PERCENT,
        "existing_timer_ms": window.timer.interval(),
        "already_at_target_sends": 0,
        "on_open_sends": 0,
        "stale_feedback_behavior_preserved": True,
        "encoded_payload_matches_demonstration": True,
        "encoded_payload_sha256": digest,
        "device_commands": 0,
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2]),
                            json.loads(Path(sys.argv[3]).read_bytes())), ensure_ascii=False))
