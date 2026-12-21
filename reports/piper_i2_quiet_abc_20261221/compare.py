"""End-to-end controller-free adapter using recorded state queries, paired timestamps and camera inputs."""
from combined import *
from links import Source
from wire import Prediction,Telemetry,recv_packet
import socket
class Playback(Prediction):
 def __init__(self,m):
    super().__init__(m)
    self.channels=socket.socketpair(type=socket.SOCK_SEQPACKET)
 def attach(self,i):
    path=c.priv(i).with_suffix('')/'pika_motor_history.json'
    self.src=Source(c.read(path)['rows']);self.receiver=Telemetry()
 def predict_window(self,pix,q,h,seq):
    a,b=self.channels
    self.src.t=q['state_feedback_ns'][-1]['gripper_ns']
    self.receiver.encode(q,self.src)
    a.sendall(json.dumps(q,allow_nan=False).encode())
    out=super().predict_window(pix,recv_packet(b),h,seq)
    b.sendall(json.dumps(dict(stamp=h[-1],p=out),allow_nan=False).encode())
    return recv_packet(a)['p']
if __name__=='__main__':
 init()
 m=Playback(Assist(make()))
 for i in [4,3,2,5,6,1,7]:
    m.attach(i)
    run(m,'Final',i)
