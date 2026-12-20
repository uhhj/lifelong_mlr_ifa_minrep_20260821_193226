"""Offline startup benchmark. Imports only, no camera or CAN handles."""
import sys,json,time,importlib
from types import SimpleNamespace
from pathlib import Path
s=Path(sys.argv[1])
sys.path.insert(0,str(s))
import runner
from piper_sdk import C_PiperInterface_V3
from pika_usb17 import PikaUsb17
profile=runner.PROFILES['I2-MLR-IFA-E15-A23-20261218']
def create():
    start=time.perf_counter_ns()
    unused=runner.Session(SimpleNamespace(active=False),None,lambda x:None,0,b3_tracking=True,profile=profile)
    return round((time.perf_counter_ns()-start)/1e6,4)
before='numpy'in sys.modules
imports={}
if sys.argv[2]=='warm':
    for name in ('i2_m6_motion','i2_m5_motion','i1_native_can'):
        start=time.perf_counter_ns()
        importlib.import_module(name)
        imports[name]=round((time.perf_counter_ns()-start)/1e6,4)
print(json.dumps([before,imports,create(),create(),'numpy'in sys.modules]))
