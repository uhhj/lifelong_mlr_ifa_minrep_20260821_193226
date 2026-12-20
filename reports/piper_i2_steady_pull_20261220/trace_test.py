"""Exercise candidate diagnostic code against recorded and generated memory fixtures."""
from trace_shadow import *
from types import SimpleNamespace as Obj
from tempfile import TemporaryDirectory
from audit_pull import Recorded,file,binary,bounded_i1_target,blend_target
from bus import TargetGuardFault
import i2_m6_motion
import textwrap

def block(f):
    raw=f.read_text()
    a=raw.index('            try:\n                target = self.bound_target')
    b=raw.index('            if reductions:',a)
    src=textwrap.dedent(raw[a:b])
    tree=ast.parse(src)
    # Execute only the original pure target calculation with recorded data.
    forbid={'command','move','enable','request_off','send','switch','stop','drain'}
    assert not any(isinstance(t,ast.Attribute) and t.attr in forbid for t in ast.walk(tree))
    return compile(tree,'<offline mapped target>','exec')
def fixture(row,prev,now,dt,measurement):
    session=Obj(bound_target=bounded_i1_target,b3_tracking=True,six=False,aligned_b1=False,
        i1_pika_usb17=True,profile=P,m5_open=True,m5_blend=blend_target,
        m6=i2_m6_motion,i1_pika_goal_mm=prev[6],cube_mm=30,last_sent=now-dt,
        native_binary=False,previous=prev)
    return dict(self=session,request=row['p'],measured=measurement,reference=prev,
        now=now,NS=1000000000,reductions=[],msg=row,stamp=row['stamp'],
        measured_ns=row['measured_at_send_ns'],pika_binary_goal=binary,TargetGuardFault=TargetGuardFault)
def run():
    init(False)
    r=shadow()
    old=block(STATION/'runner.py')
    new=block(SIDE/'runner.py')
    total=0
    for i in range(5):
        rec=Recorded(i);prev=rec.initial['initial'];t=rec.initial['mono_ns']
        for row in rec.sent:
            now=row['mono_ns']
            a,b=[fixture(row,prev,now,now-t,row['measured_at_send'])for _ in range(2)]
            exec(old,a);exec(new,b)
            assert a['target']==b['target'] and a['reductions']==b['reductions']
            assert max(abs(z-v)for z,v in zip(a['target'][:6],row['sent'][:6]))<1.e-10
            assert not hasattr(b['self'],'pika_sample_at_exception')
            total+=1;t=now;prev=row['sent']
    assert total==1128
    after=compile(textwrap.dedent(FULL),'<post-stop>','exec')
    state=Obj(widths=[],joints=[])
    motor=read(file(5).with_suffix('')/'pika_motor_history.json')
    stop=motor['stop_ns'];rows=motor['rows']
    assert len(rows)>64 and len(rows[0])==10
    class Memory:
        def __init__(self,values):self.values=values
        def motor_history(self,after):
            if self.values is None:raise OSError('fixture disconnected')
            return [v for v in self.values if v[0]>after]
    cases=[]
    with TemporaryDirectory(dir=D)as tmp:
        def validate(name,sess,buffer,active=True):
            path=Path(tmp)/(name+'.jsonl');log=[]
            context=dict(was_active=active,i1_pika_usb17=True,session=sess,profile=P,log=log.append,
                    path=path,stop_at=stop,state=state,gripper=Memory(buffer))
            exec(after,context)
            out=path.with_suffix('')/'pika_motor_history.json'
            if not active:
                assert not out.exists() and not log
                return
            assert log[0]['event']=='pika_motor_history',log
            return read(out)
        valid=validate('recorded',b['self'],rows)
        assert valid['rows']==rows and valid['pending_at_exception']is None
        validate('preview',b['self'],rows,False)
        for idx,bad in enumerate([-.07,105.,float('nan')]):
            seen=[]
            for code in [old,new]:
                ff=fixture(row,prev,now,37000000,[*row['measured_at_send'][:6],bad])
                ff['measured_ns']=dict(row['measured_at_send_ns'],gripper_ns=stop-20000000)
                try:exec(code,ff)
                except ValueError as ex:seen.append((type(ex).__name__,str(ex)))
            assert len(seen)==2 and seen[0]==seen[1]
            sample=[stop-20000000,bad,0.1,2,964,64,24.,.5,27,35]
            state.widths=[(sample[0],sample[1],64,964)]
            state.joints=[(stop-20000000,stop-21000000,row['q'][:6])]
            data=validate('bad'+str(idx),ff['self'],[sample])
            assert data['pending_at_exception']['measured_at_send'][6]==data['motor_at_exception'][1]
            assert data['motor_at_exception'][0]==sample[0] and data['width_rows'] and data['joint_rows']
            lost=validate('missing'+str(idx),ff['self'],None)
            assert lost['error'] and lost['pending_at_exception'] and lost['motor_at_exception']is None
            cases.append(dict(same_exception=True,exact_match=True,offline_fallback=True))
    assert unchanged()
    save('trace_verified.json',dict(**r,frames=total,archived_rows=len(rows),generator_tests=cases,preview_skipped=True,
         checked_usb_history=True,station_ok=True,no_live_access=True,installed=False))
    print('PASS',total,len(rows),len(cases),flush=True)
if __name__=='__main__':run()
