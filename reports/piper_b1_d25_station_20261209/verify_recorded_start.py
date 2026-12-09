"""Check the observed J5 feedback offsets and compare SDK packets in memory."""
import json, os, sys
from pathlib import Path
from types import ModuleType,SimpleNamespace
from verify_b1_gui import SimulatedArm
from PyQt5.QtWidgets import QApplication
from piper_sdk import C_PiperInterface_V3
from piper_sdk.interface.piper_interface_v3 import PiperParser


class PacketBuffer:
    CAN_STATUS=SimpleNamespace(SEND_MESSAGE_SUCCESS=object())

    def __init__(self):
        self.frames=[]

    def SendCanMessage(self,can_id,data):
        self.frames.append((can_id,bytes(data).hex()))
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


class OfflineEncoder:
    # Use the installed SDK's actual limit handling, joint builders and parser.
    # No SDK interface or CAN transport is ever initialized.
    _CalJointSDKLimit=C_PiperInterface_V3._CalJointSDKLimit
    _JointCtrl_12=C_PiperInterface_V3._JointCtrl_12
    _JointCtrl_34=C_PiperInterface_V3._JointCtrl_34
    _JointCtrl_56=C_PiperInterface_V3._JointCtrl_56
    JointCtrl=C_PiperInterface_V3.JointCtrl

    def __init__(self):
        self._start_sdk_joint_limit=False
        self.ArmMsgType=C_PiperInterface_V3.ArmMsgType
        self.tx_msg=C_PiperInterface_V3.PiperMessage()
        self._parser=PiperParser()
        self._arm_can=PacketBuffer()


def verify(manual, evidence):
    namespace=ModuleType('scripts')
    namespace.__path__=[str(manual/'scripts')]
    sys.modules['scripts']=namespace
    from scripts.joint_control_window import JointControlWindow, B1_DENSE_START_MDEG
    expected=tuple(evidence['target_mdeg'])
    assert expected==B1_DENSE_START_MDEG
    app=QApplication([])
    result={}
    for name,near in [('recorded',list(evidence['observed_feedback_mdeg'])),
                      ('other_axes_off_j5_max',list(evidence['observed_feedback_mdeg'])),
                      ('only_j5_diff_recorded',list(expected)),('only_j5_diff_high',list(expected))]:
        if 'only_j5_diff_recorded'==name:near[4]=70270
        if name in ('only_j5_diff_high','other_axes_off_j5_max'):near[4]=70337
        if name=='other_axes_off_j5_max':near[0]+=2500
        drive=SimulatedArm(near)
        widget=JointControlWindow(drive)
        widget.show()
        assert drive.calls==[]
        widget.b1_start_button.click()
        assert drive.calls==[] and widget.timer.isActive()
        # Keep J5 feedback fixed at its original encoder angle throughout the test.
        # Other joints follow the previous command.
        for i in range(25):
            if not widget.timer.isActive():break
            drive.joints[4]=near[4]
            widget.control_arm()
        commands=[data for op,data in drive.calls if op=='joints']
        assert commands and all(cmd[4]==70000 for cmd in commands)
        assert commands[-1]==expected and not widget.timer.isActive()
        encoder=OfflineEncoder()
        encoder.JointCtrl(*commands[-1])
        frames=encoder._arm_can.frames
        assert [a for a,_ in frames]==[0x155,0x156,0x157]
        assert [b for _,b in frames]==evidence['source_frame_hex']
        result[name]={'start_mdeg':near,'ticks':len(commands),'j5_first_mdeg':commands[0][4],
                      'j5_max_mdeg':max(c[4] for c in commands),'final_mdeg':list(commands[-1])}
        widget.close()
    print(json.dumps(dict(simulations=result,device_commands=0,
                          final_three_sdk_payloads=[b for _,b in frames],match_original=True)))


if __name__=='__main__':
    verify(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes()))
