"""Exercise the installed Joint Control through a separate, offscreen manual app and simulated arm."""
import os,sys,json
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
proj=Path(__file__).resolve().parents[3]
manual=proj/'official_ui_teleop_v1'
sys.path[:0]=[str(manual),str(proj/'diagnostics/b1_d25_joint_preset_bgo3y0q1')]
from verify_b1_gui import SimulatedArm
import piper_ui as g
from scripts import joint_control_window as j
def no_device(*args,**kwargs):raise AssertionError('unexpected real device access')
g.C_PiperInterface_V3=g.PikaUsb17=no_device
app=g.QApplication([])
window=g.MainWindow()
window.show()
app.processEvents()
assert window.piper is None and window.pika_device is None
assert g.JointControlWindow is j.JointControlWindow
drive=SimulatedArm(j.I2_DENSE_START_MDEG)
panel=window.joint_control_window=g.JointControlWindow(drive)
window.open_joint_control_window()
app.processEvents()
button=panel.i2_start_button
assert button.isVisible() and panel.rect().contains(button.geometry())
assert button.geometry().top()>panel.b3_start_button.geometry().bottom()
assert not panel.timer.isActive() and not drive.calls
button.click()
assert not panel.timer.isActive() and not drive.calls
print(json.dumps(dict(label=button.text(),visible=True,below_b3=True,automatic_sends=0,usb_connected=False,
                      size=[panel.width(),panel.height()],hardware_commands=0),ensure_ascii=False))
window.close()
