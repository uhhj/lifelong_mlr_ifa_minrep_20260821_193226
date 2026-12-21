"""Offline audit of the existing broker encoder using a disconnected byte sink.
No serial descriptors or sockets are opened. This is not proof of historical wire traffic.
"""
from provenance import *
from incident import codebook
import ast,struct,types,itertools
def describe(actor,op,request,packet,accepted,before,after,width):
    r=dict(client=actor,op=op,request=request,before=before,after=after,bytes=len(packet),accepted=accepted,
           packet_sha=hashlib.sha256(packet).hexdigest(),device_ack=None)
    if op=='move':
        code,rad,term=struct.unpack('<Bf2s',packet)
        r.update(opcode=code,position=float(rad),decoded_mm=width(rad),framing=term==b'\r\n')
    return r
class Sink:
    def __init__(self):
        self.fd=None;self.out=[]
    def open(self):return None
    def write(self,fd,packet):
        assert fd is None
        self.out.append(packet)
        return len(packet)
def isolated():
    # Evaluate the existing position dictionary and request method in a fake namespace.
    sink=Sink()
    ns={'struct':struct,'os':types.SimpleNamespace(write=sink.write),'time':time}
    tree=ast.parse((S/'pika_usb17.py').read_text())
    for a in tree.body:
        if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','') in ('CLOSE_MM','OPEN_MM','POSITION'):
            exec(compile(ast.Module(body=[a],type_ignores=[]),'current_table','exec'),ns)
        if isinstance(a,ast.ClassDef)and a.name=='SerialLink':
            call=next(n for n in a.body if isinstance(n,ast.FunctionDef)and n.name=='request')
    for a in ast.parse((S/'pika17_guard/boundary.py').read_text()).body:
        if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')in ('ON','OFF'):
            exec(compile(ast.Module(body=[a],type_ignores=[]),'current_toggle','exec'),ns)
    exec(compile(ast.Module(body=[call],type_ignores=[]),'current_encoder','exec'),ns)
    return sink,ns['request']
def main():
    initstate=station()
    m,width=codebook()
    sim,req=isolated()
    def one(actor,op,v=None):
        pre=time.monotonic_ns()
        ts=req(sim,dict(op=op,width_mm=v))
        packet=sim.out[-1]
        r=describe(actor,op,v,packet,len(packet),pre,ts,width)
        assert pre<=ts and r['device_ack'] is None
        if op=='move':
            assert r['position']==m[v] and r['opcode']==23 and r['framing'] and abs(r['decoded_mm']-v)<.02
        return r
    tested=0
    for key in m:one('codebook','move',key)
    # Every interleaving of the nominal opening and one example press from each of two other clients.
    observed=[]
    for a,b in itertools.product(['enable','disable',30,70],repeat=2):
        case=[('sim_A',a),('sim_B',b),('policy',55)]
        for chain in itertools.permutations(case):
            reps=[one(name,'move',q)if isinstance(q,int)else one(name,q)for name,q in chain]
            p,=[x for x in reps if x['client']=='policy']
            observed.append(p['decoded_mm'])
            tested+=1
    assert len(set(observed))==1 and tested==96
    assert initstate==station()
    result=dict(scenarios=tested,decoded_mm=observed[0],unique_outputs=len(set(observed)),all_widths=len(m),
         simulator_requests=len(sim.out),historical_wire_capture=False,real_writes=0,trace_fields=sorted(p.keys()),
         client_count_simulated=3,applies_to='nominal broker software encoding only',station=initstate)
    save('offline_trace',result)
    print(json.dumps(result))
if __name__=='__main__':main()