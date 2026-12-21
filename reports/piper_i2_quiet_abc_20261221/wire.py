"""Worker-local transport and camera adapters. Raw controller readings are never replaced."""
import socket,json,time
from collections import deque
def recv_packet(sock):
    # Local AF_UNIX SOCK_SEQPACKET. Determine the exact datagram size before removing it.
    buf=bytearray(8192)
    n,_,flags,_=sock.recvmsg_into([buf],0,socket.MSG_TRUNC|socket.MSG_PEEK)
    if n==0:raise EOFError('peer closed')
    return json.loads(sock.recv(n))
class Telemetry:
    def __init__(self):self.history=deque()
    def encode(self,q,gripper):
        meta=q['state_feedback_ns']
        start=meta[0]['gripper_ns']-100000000
        last=meta[-1]['gripper_ns']
        tail=self.history[-1][0] if self.history else start
        if tail<last:
            for row in gripper.motor_history(max(tail,start)):self.history.append(row)
        while self.history and self.history[0][0]<=start:self.history.popleft()
        # Only the raw position field participates in the original Position exclusion.
        # Retain the original sample in the archive and controller path.
        good=None;replaced={};count=0
        for row in self.history:
            if row[0]>last:break
            count+=1
            if -.5<=row[2]<=3.:good=(row[0],row[1])
            elif good is not None:replaced[row[0]]=good
        q['sync_fixes']=[[k,*replaced[b['gripper_ns']]] for k,b in enumerate(meta) if b['gripper_ns']in replaced]
        q['sync_rows']=count
        return q
def for_model(raw):
    fixes=raw.get('sync_fixes',[])
    if not fixes:return raw
    q=dict(raw,state_rows=list(raw['state_rows']))
    for k,t,w in fixes:
        q['state_rows'][k]=list(q['state_rows'][k])
        q['state_rows'][k][6]=w
        if k==len(q['state_rows'])-1:q['q']=list(raw['q']);q['q'][6]=w
    return q
class WindowSource:
    """Use the existing real suffix implementation. It never pads images or feeds the watchdog."""
    def __init__(self):
        from reacquire import Reacquire
        self.source=Reacquire()
    def choose(self,groups,previous):return self.source.choose(groups,previous)
class Prediction:
    def __init__(self,m):self.model=m
    def __getattr__(self,n):return getattr(self.model,n)
    def predict_window(self,pixels,query,stamps,sequences):
        p=self.model.predict_window(pixels,for_model(query),stamps,sequences)
        self.model.trace.update(sync_repairs=len(query.get('sync_fixes',[])),sync_motor_rows=query.get('sync_rows',0))
        return p
