"""Identify the existing PiPER console by X11 client, exact title and process."""
import sys, os, ctypes as C, subprocess, json
from pathlib import Path
L,P,I=C.c_ulong,C.c_void_p,C.c_int
class Spec(C.Structure):
    _fields_=[('client',L),('mask',C.c_uint)]
class Value(C.Structure):
    _fields_=[('spec',Spec),('length',C.c_long),('value',P)]
class Message(C.Structure):
    _fields_=[('type',I),('serial',L),('send_event',I),('display',P),('window',L),
              ('message_type',L),('format',I),('data',C.c_long*5)]
class Event(C.Union):
    _fields_=[('client',Message),('pad',C.c_long*24)]
def func(lib,name,T,*args):
    f=getattr(lib,name)
    f.argtypes=args
    f.restype=T
    return f
def clientpid(w,d):
    res=C.CDLL('libXRes.so.1')
    val=C.POINTER(Value)()
    n=C.c_long()
    f=func(res,'XResQueryClientIds',I,P,C.c_long,C.POINTER(Spec),C.POINTER(C.c_long),C.POINTER(C.POINTER(Value)))
    rc=f(d,1,C.byref(Spec(w,2)),C.byref(n),C.byref(val))
    if not n.value:return None
    ids=[func(res,'XResGetClientPid',I,C.POINTER(Value))(C.byref(val[j]))for j in range(n.value)]
    assert len(ids)==1 and ids[0]>0
    func(res,'XResClientIdsDestroy',None,C.c_long,C.POINTER(Value))(n,val)
    return ids[0]
def main(station,action,expect):
    lines=subprocess.check_output(['xwininfo','-root','-tree'],text=True).splitlines()
    title='PiPER 策略测试台 · 完整执行 · CAN 六轴 / Pika USB 夹爪'
    matches=[a.strip() for a in lines if '"'+title+'": ("tk" "Tk")'in a]
    if not matches:print('no-open-console');return
    assert len(matches)==1
    w=int(matches[0].split()[0],16)
    x=C.CDLL('libX11.so.6')
    d=func(x,'XOpenDisplay',P,C.c_char_p)(None)
    assert d
    try:
        pid=clientpid(w,d)
        print('desktop',hex(w),pid,flush=True)
        assert pid==int(expect)
        p=Path('/proc')/str(pid)
        assert p.stat().st_uid==os.getuid()
        args=p.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
        base=station.parent/'offline_training'
        assert action in ('old','new','close')
        if action=='new':
            assert args[-3:]==[str(base/'i2_retain_console_20261220/panel_retain.py'),str(station),'preview']
        else:
            assert args==['/usr/bin/python3','-B',str(station/'desktop.py')]
        if action=='close':
            assert not any(t.read_text().strip() for t in p.glob('task/[0-9]*/children'))
        if action!='close':return
        assert not any(b'runner.py\0' in f.read_bytes()for f in Path('/proc').glob('[0-9]*/cmdline') if f.stat().st_uid==os.getuid())
        protocol=subprocess.check_output(['xprop','-id',hex(w),'WM_PROTOCOLS'],text=True)
        assert 'WM_DELETE_WINDOW' in protocol
        atom=func(x,'XInternAtom',L,P,C.c_char_p,I)
        e=Event()
        e.client.type=33;e.client.window=w;e.client.display=d;e.client.format=32
        e.client.message_type=atom(d,b'WM_PROTOCOLS',1)
        e.client.data[0]=atom(d,b'WM_DELETE_WINDOW',1)
        assert e.client.data[0] and e.client.message_type and clientpid(w,d)==pid
        assert func(x,'XSendEvent',I,P,L,I,C.c_long,C.POINTER(Event))(d,w,0,0,C.byref(e))
        func(x,'XFlush',I,P)(d)
        print('normal window close requested')
    finally:func(x,'XCloseDisplay',I,P)(d)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
