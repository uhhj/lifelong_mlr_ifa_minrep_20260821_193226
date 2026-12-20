"""Read-only measurement of the kernel receive buffer on an independent socket."""
import socket,struct,json,time,collections
from statistics import median
if __name__ == '__main__':
    ids={*range(0x150,0x160), *range(0x470,0x472), *range(0x261,0x267),0x2a5,0x2a6,0x2a7,0x2a1,0x2a8}
    m=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
    def mem():return struct.unpack('=9I',m.getsockopt(socket.SOL_SOCKET,getattr(socket,'SO_MEMINFO',55),36))
    out=[]
    try:
     m.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,b''.join(struct.pack('=II',i,0xc00007ff)for i in sorted(ids)))
     m.bind(('can0',))
     m.setblocking(False)
     t=time.monotonic()
     while time.monotonic()-t<.85:
      now=time.monotonic();time.sleep(.045)
      a=mem()
      dur=(time.monotonic()-now)
      q=collections.Counter()
      while True:
       try:data=m.recv(72)
       except BlockingIOError:break
       q[struct.unpack_from('=I',data)[0]]+=1
      out.append([round(dur*1000,3),a[0],a[1],a[8],sum(q.values()),sum(q.get(v,0) for v in (0x2a5,0x2a6,0x2a7))])
    finally:m.close()
    print(json.dumps([time.strftime("%Y-%m-%d %H:%M:%S"),out,median([x[1]/x[4] for x in out if x[4]]) if sum(x[4] for x in out)else None, (sum(x[4]for x in out)/(time.monotonic()-t))]))
