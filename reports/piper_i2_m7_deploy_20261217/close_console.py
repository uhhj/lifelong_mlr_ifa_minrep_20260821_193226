"""Request normal window close for the one idle Tk console via WM_DELETE_WINDOW."""
import ctypes as c
import sys
from pathlib import Path
pid,window=sys.argv[1:]
p=Path('/proc')/pid
args=(p/'cmdline').read_bytes().split(b'\0')
assert b'--idle' in args and any(x.endswith(b'/duration_m6_30s_20261217/panel30.py')for x in args)
assert not (p/'task'/pid/'children').read_text().strip()
x=c.CDLL('libX11.so.6')
x.XOpenDisplay.restype=c.c_void_p
d=c.c_void_p(x.XOpenDisplay(None))
assert d
x.XInternAtom.restype=c.c_ulong
xid=int(window,16)
win=c.c_ulong(xid)
title=c.c_char_p()
assert x.XFetchName(d,win,c.byref(title))
assert b'PiPER' in title.value and '策略测试台'.encode() in title.value
a=(c.c_long*24)()
a[0]=33
a[3]=d.value
a[4]=xid
a[5]=x.XInternAtom(d,b'WM_PROTOCOLS',0)
a[6]=32
a[7]=x.XInternAtom(d,b'WM_DELETE_WINDOW',0)
assert x.XSendEvent(d,win,False,0,c.byref(a))
x.XSync(d,0)
x.XCloseDisplay(d)
print('requested normal close')
