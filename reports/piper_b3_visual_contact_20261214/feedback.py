"""Read-only comparison of terminal Pika data, recorder timing, and a mock broker."""
from pathlib import Path
import sys,struct,json,hashlib,math
from unittest.mock import patch
from build import stage_path,ROOT,save
import numpy as np

def rows(file):return [json.loads(v) for v in file.read_bytes().splitlines() if v.strip()]
def r(v):return round(float(v),4)
def audit(station):
    stage=stage_path(station)
    sys.path.insert(0,str(stage))
    import pika_usb17 as usb
    from pika17_guard.boundary import width
    from bus import bounded_target
    logs=station.parent/'policy_runs'
    f,=logs.glob('20261214_171831_*_B3-Drawer-J35-OBS55-E03-Retry15-20261214.jsonl')
    a=rows(f)
    b=[x for x in a if x.get('sent') and x.get('mode')=='execute']
    c=[x for x in rows(f.with_suffix('')/'inputs.jsonl') if x['mode_at_query']=='execute']
    t0=b[75]['pika_17_dispatch']['usb_written_ns']
    end=a[-1]['mono_ns']
    file=station.parents[1]/'diagnostics/piper_passive_autoreconnect/frames-00000477.bin'
    raw=file.read_bytes()
    obs=[]
    for w,t,i,meta,d in struct.iter_unpack('<QQII8s',raw):
        if t0-500000000<t<end+500000000 and i==0x2a8:
            p,cur,status,_=struct.unpack('>ihBB',d)
            obs.append([r((t-t0)*1e-6),p,cur,status])
    # Raw first field is kept in its own integer units. It is not a caliper width.
    first_neg=next(j for j,z in enumerate(obs) if z[1]<0)
    valley=min(range(len(obs)),key=lambda i:obs[i][1])
    back=next(j for j,z in enumerate(obs) if j>valley and z[1]>=0)
    timing=r((c[-1]['stamp']-t0)*1e-6)
    pair=min(obs,key=lambda z:abs(z[0]-timing))
    firstoff=next(z for z in obs if z[0]>timing and z[3]==0)
    w=c[-1]['q'][6]
    def angle(w):
        lo,hi=-.3,1.6
        for _ in range(64):
            m=(lo+hi)/2
            if width(m)<w:lo=m
            else:hi=m
        return (lo+hi)/2
    codes={str(k):r(width(struct.unpack('<Bf2s',usb.POSITION[k])[1])) for k in [15,55]}
    writes=[x['pika_17_dispatch']['sent_mm'] for x in b if x['pika_write_sent']]
    assert writes==[55,15] and len(c)==len(b)+1 and w<0 and pair[1]<0
    stall=[x['gripper_at_image'] for x in b[80:136]]
    xcan=np.asarray([v[:3] for v in obs if 145<v[0]<2110])
    assert len(xcan)>350
    # Test packet fragmentation, signed fields, replay pagination and original STOP behavior off-device.
    # Position below comes from inversion for a synthetic test only, never from a physical angle measurement.
    def pkt(pos):
        return json.dumps(dict(motor=dict(Position=pos,Speed=-99,Current=-1043),motorstatus=dict(
            DriverTemp=20,MotorTemp=21,Voltage=24.0,BusCurrent=1,Status="0x40"))).encode()+b'\n'
    mock=usb.SerialLink(None)
    payload=b''.join(pkt(angle(z)) for z in [55]*100+[52]*55+[10.66,1.34,w])
    chunks=[payload[i:i+491] for i in range(0,len(payload),491)]
    mock.fd=123
    with patch.object(usb.SerialLink,'open',lambda self:None),patch.object(usb.os,'read',side_effect=chunks+[BlockingIOError()]*10):
        for _ in range(4):mock.receive()
    class Client:
        def _request(self,name,**kw):return mock.request(dict(op=name,**kw))
    data=usb.PikaUsb17.motor_history(Client(),0)
    assert len(data)==158 and len(mock.rows)==128
    assert all(row[:2]+row[5:6]+row[4:5]==z for row,z in zip(data[-128:],mock.rows))
    assert math.isclose(mock.rows[-1][1],w,abs_tol=1.e-6)
    try:
        bounded_target(b[-1]['sent'],c[-1]['q'],b[-1]['sent'],1./30.,arm_only=True,b3_tracking=True)
    except Exception as e:
        error=str(e)
        assert '实测开度超出绝对范围' in error
    else:raise AssertionError('existing check missing')
    assert (stage/'bus.py').read_bytes()==(station/'bus.py').read_bytes()
    return dict(terminal=dict(input_ms=timing,usb_mm=r(w),derived_rad=r(angle(w)),end_ms=r((end-t0)*1e-6),
                             written_mm=writes,decoded_mm=codes),
           matching_can=dict(first_negative=obs[first_neg],minimum=obs[valley],nearest=pair,
                             first_nonnegative=obs[back],first_zero_status=firstoff,
                             n_negative=sum(z[1]<0 for z in obs),file_sha256=hashlib.sha256(raw).hexdigest()),
           stall=dict(usb_samples=len(stall),can_samples=len(xcan),can_position_raw_median=r(np.median(xcan[:,1])),
                      usb_median_abs_mA=r(np.median([abs(x['current_ma']) for x in stall])),
                      can_current_raw_abs_median=r(np.median(abs(xcan[:,2])))),
           synthetic=dict(n=len(data),legacy_n=len(mock.rows),preserved_mm=r(data[-1][1]),stop=error))
if __name__=='__main__':save(ROOT/'feedback.json',audit(Path(sys.argv[1])))
