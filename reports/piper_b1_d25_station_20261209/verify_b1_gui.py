"""Exercise both real Qt buttons using only an in-memory joint drive."""
import importlib, json, math, os, sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace

os.environ['QT_QPA_PLATFORM']='offscreen'
from PyQt5.QtWidgets import QApplication


class SimulatedArm:
    def __init__(self, joints):
        self.joints=list(joints)
        self.calls=[]
        self.age=0.

    def GetArmJointMsgs(self):
        data={f'joint_{i}':v for i,v in enumerate(self.joints,1)}
        return SimpleNamespace(joint_state=SimpleNamespace(**data),time_stamp=time.time()-self.age)

    def GetArmLowSpdInfoMsgs(self):
        data={f'motor_{i}':SimpleNamespace(foc_status_code=0x40) for i in range(1,7)}
        return SimpleNamespace(**data,time_stamp=time.time()-self.age)

    def MotionCtrl_2(self,*values):
        assert values==(0x01,0x01,1,0x00)
        self.calls.append(('mode',values))

    def JointCtrl(self,*values):
        assert len(values)==6 and all(abs(v-j)<=500 for v,j in zip(values,self.joints))
        self.calls.append(('joints',values))
        self.joints=list(values)


def verify(scripts, manual):
    namespace=ModuleType('scripts')
    namespace.__path__=[str(scripts),str(manual/'scripts')]
    sys.modules['scripts']=namespace
    ui=importlib.import_module('scripts.joint_control_window')
    assert Path(ui.__file__).resolve()==(scripts/'joint_control_window.py').resolve()
    assert ui.I1_START_MDEG!=ui.B1_DENSE_START_MDEG and len(ui.B1_DENSE_START_MDEG)==6
    app=QApplication([])
    fake=SimulatedArm(ui.I1_START_MDEG)
    window=ui.JointControlWindow(fake)
    window.show()
    assert window.center_button.isVisible() and window.random_button.isVisible()
    assert window.i1_start_button.isVisible() and window.b1_start_button.isVisible()
    assert window.timer.interval()==40 and ui.MOTION_SPEED_PERCENT==1
    assert not window.timer.isActive() and not fake.calls
    results={}
    for label, attr, target in [('I1','i1_start_button',ui.I1_START_MDEG),('B1','b1_start_button',ui.B1_DENSE_START_MDEG)]:
        button=getattr(window,attr)
        offset=(2100,-3400,110,-123,0,499)
        fake.joints=[g+d for g,d in zip(target,offset)]
        last=len(fake.calls)
        button.click()
        assert window.sent==fake.joints and window.target==list(target) and window.timer.isActive()
        assert label in window.motion_status.text() and len(fake.calls)==last
        for slider,deg in zip(window.sliders,target):
            mrad=round(math.radians(deg/1000)*1000)
            shown=min(slider.maximum(),max(slider.minimum(),mrad))
            assert slider.value()==shown
            if mrad!=shown:
                value_label=window.value_labels[window.sliders.index(slider)].text()
                assert f"{deg / 1000:.3f}°" in value_label
        for _ in range(10):
            if not window.timer.isActive():break
            window.control_arm()
        assert window.sent==list(target)==fake.joints and not window.timer.isActive()
        assert fake.calls[-1]==('joints',tuple(target))
        results[label]={'ticks':(len(fake.calls)-last)//2,'target_mdeg':target,'label':button.text()}
        last=len(fake.calls)
        button.click()
        assert not window.timer.isActive() and len(fake.calls)==last
    fake.joints=list(ui.I1_START_MDEG)
    last=len(fake.calls)
    window.b1_start_button.click()
    assert window.timer.isActive() and window.target==list(ui.B1_DENSE_START_MDEG)
    window.i1_start_button.click()
    assert not window.timer.isActive() and window.target==list(ui.I1_START_MDEG) and len(fake.calls)==last
    fake.joints[4]=70270
    assert window.sync_feedback() and window.sent[4]==70270
    assert window.sliders[4].value()==window.sliders[4].maximum()==1220
    assert '70.270°' in window.value_labels[4].text()
    fake.age=1.
    window.b1_start_button.click()
    assert window.target is None and not window.timer.isActive() and len(fake.calls)==last
    window.close()
    print(json.dumps(dict(buttons=results,handover='pass',open_sends=0,at_target_sends=0,device_commands=0),ensure_ascii=False))


if __name__=='__main__':
    verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
