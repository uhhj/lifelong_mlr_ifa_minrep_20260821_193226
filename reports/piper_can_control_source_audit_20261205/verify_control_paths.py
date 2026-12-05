"""Drive each strategy guard through its real SDK with intercepted CAN writes."""
import inspect
import json
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
from unittest.mock import patch

import can


def sdk_guard_audit(console, fixture_path, cases):
    sys.path.insert(0, str(console))
    import agilex_arm
    import pika_binary_usb
    import runner

    fixture = runpy.run_path(str(fixture_path),run_name="guard_fixture")
    run_case = fixture["run_case"]
    virtual = run_case.__globals__["VirtualCAN"]
    real_arm = agilex_arm.AgileXArm
    open_options, frames, closed = [], [], []

    class MockSocket:
        def getsockopt(self, level, name, length):
            return bytes(length)

    class MockBus(can.BusABC):
        def __init__(self, **opts):
            self.socket = MockSocket()
            self.read, self.peer = socket.socketpair()
            open_options.append(opts.copy())
            super().__init__(channel="intercepted")

        def fileno(self):
            return self.read.fileno()

        def send(self, message, timeout=None):
            frames.append({"can_id":f"0x{message.arbitration_id:x}", "data":bytes(message.data).hex()})

        def shutdown(self):
            if not self._is_shutdown:
                closed.append(True)
                self.read.close()
                self.peer.close()
            super().shutdown()

        def _recv_internal(self, timeout):
            return None, False

        def _apply_filters(self, filters):
            pass

    class SDKArmFixture(virtual):
        def __init__(self, stack, events, fault):
            super().__init__(stack,events,fault)
            self.real = real_arm("can0")

        def drain(self, state, *, after_stop=False):
            if "after_stop" in inspect.signature(self.real.drain).parameters:
                self.real.drain(state, after_stop=after_stop)
            else:
                self.real.drain(state)
            super().drain(state,after_stop=after_stop)

        def start_joint_mode(self):
            self.real.start_joint_mode()
            super().start_joint_mode()

        def command(self, target, receipt):
            self.real.command(target,receipt)
            super().command(target,[])

        def stop(self):
            self.real.stop()
            super().stop()

        def close(self):
            self.real.close()
            super().close()

    run_case.__globals__["VirtualCAN"] = SDKArmFixture
    results = {}
    with patch.object(can.interface,"Bus",MockBus), patch.object(can,"Bus",MockBus):
        for case in cases:
            start=(len(frames),len(open_options),len(closed))
            with tempfile.TemporaryDirectory(prefix="piper-can-audit-") as tmp:
                outcome=run_case(runner,pika_binary_usb,Path(tmp),case)
            observed=frames[start[0]:]
            opened=open_options[start[1]:]
            assert len(opened) == len(closed)-start[2] and opened
            assert all(o["local_loopback"] is False for o in opened)
            counts={}
            for row in observed:
                key=row["can_id"]
                counts[key]=counts.get(key,0)+1
            assert not counts.get("0x471",0), (case,counts)
            if case in ("preview_stop_disabled","preview_only","cancel_confirm","confirm_without_click"):
                assert not observed, (case,observed[:5])
            else:
                assert observed and observed[-1]["can_id"]=="0x150" and observed[-1]["data"].startswith("01")
                assert counts["0x150"]==1
                if case in ("no_enable_ack","cancel_after_confirm"):
                    assert counts=={"0x150":1}
            results[case]=dict(can_ids=counts,sockets_opened=len(opened),sockets_closed=len(closed)-start[2],
                               local_loopback=opened[0]["local_loopback"],flow=outcome)
    return results


def manual_slider_audit(ui):
    os.environ["QT_QPA_PLATFORM"]="offscreen"
    sys.path.insert(0,str(ui))
    from PyQt5.QtWidgets import QApplication
    from scripts.joint_control_window import JointControlWindow
    app=QApplication.instance() or QApplication([])
    emitted=[]
    class Sink:
        def MotionCtrl_2(self,*args):
            emitted.append(("mode",args))
        def JointCtrl(self,*args):
            emitted.append(("joints",args))

    window=JointControlWindow(Sink())
    assert emitted==[]
    initial=[slider.value() for slider in window.sliders]
    window.sliders[0].setValue(10)
    assert [name for name,_ in emitted]==["mode","joints"]
    assert emitted[1][1][0]!=0 and emitted[1][1][1:]==(0,0,0,0,0)
    window.close()
    app.processEvents()
    return dict(open_sends=0,fresh_slider_initial_values=initial,first_J1_change_emitted=emitted,
                joint_target_unit="millidegrees")


if __name__=="__main__":
    if sys.argv[1]=="manual":
        content=manual_slider_audit(Path(sys.argv[2]).resolve())
        output=Path(sys.argv[3])
    else:
        console,fixture,output=(Path(arg).resolve() for arg in sys.argv[1:4])
        content=sdk_guard_audit(console,fixture,sys.argv[4:])
    output.write_text(json.dumps(content,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(content,ensure_ascii=True),flush=True)
