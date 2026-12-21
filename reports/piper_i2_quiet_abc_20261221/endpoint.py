"""Offline composition and transport regression with no device, action sink or GUI."""
from links import *
from motor import MotorAudit
from wire import WindowSource
class LocalEndpoint:
    def __init__(self,source):
        self.source=source
        self.decoder=Telemetry()
        self.observations=MotorAudit()
        self.pair=socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.source_window=WindowSource()
    def motor_history(self,after):
        delta=self.source.motor_history(after)
        self.observations.update(delta)
        return delta
    def query(self,raw):
        q=self.decoder.encode(dict(raw),self)
        a,b=self.pair
        a.sendall(json.dumps(q,ensure_ascii=False,allow_nan=False).encode())
        return recv_packet(b)
    def close(self):
        for s in self.pair:s.close()
def check():
    # Cross-check invalid positions and unrelated current values against the shipped decoder.
    fixed=0;count=0
    for i in range(1,8):
        path=c.priv(i).with_suffix('')
        motor=c.read(path/'pika_motor_history.json')['rows']
        for inject in (False,True):
            src=Source([x[:]for x in motor])
            if inject:
                src.m[207][2]=5.3
                src.m[212][4]=1e6
            endpoint=LocalEndpoint(src)
            for j in range(70,len(motor),11):
                ids=list(range(j-42,j+1,6))
                if 207<=j<=249:ids[2]=207;ids.sort()
                src.t=src.m[ids[-1]][0]
                meta=[dict(gripper_ns=src.m[k][0])for k in ids]
                rows=[[0.]*6+[src.m[k][1]]for k in ids]
                q=dict(q=rows[-1],state_feedback_ns=meta,state_rows=rows)
                wire=endpoint.query(q)
                base=WidthHistory()
                for r in src.m[:ids[-1]+1]:
                    if r[0]>meta[0]['gripper_ns']-100000000:base.ingest(r)
                expected,changed=base.frame(q,[0]*len(ids),meta)
                result=for_model(wire)
                assert result['state_rows']==expected['state_rows'] and q['state_rows']==rows
                assert result['q']==expected['q']
                fixed+=len(changed);count+=1
            endpoint.close()
    assert fixed>0
    return dict(count=count,injected_repairs=fixed,no_writes=True)
if __name__=='__main__':
    r=check();write('endpoint',r);print(r)
