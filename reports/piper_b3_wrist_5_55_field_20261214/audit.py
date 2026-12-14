"""Read-only B3 wrist archive analysis. Only completed field runs in this time range."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np

def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    a=rows(f)
    b=[r for r in a if r.get('sent') and r.get('mode')=='execute']
    o={r["stamp"]:r for r in rows(f.with_suffix('')/'inputs.jsonl') if r["mode_at_query"]=='execute'}
    return a,b,[o[r['stamp']] for r in b]
def wall(e,r):
    return datetime.fromtimestamp((e['wall_ns']+r['mono_ns']-e['mono_ns'])/1e9,timezone(timedelta(hours=8))).strftime('%H:%M:%S')

import cv2
cv2.setNumThreads(1)
def r(x):return round(float(x),3)
def select(station):
    logs=station.parent/'policy_runs'
    key='B3-Drawer-J35-Wrist-E03-5-20261214'
    def one(s,k):
        f, = logs.glob('20261214_'+s+'_*_'+k+'.jsonl')
        return f
    latest=[one(s,key)for s in ["192106","192223","192404","192526","192724","192854","193003","193200","193304","193354","193550"]]
    previous=[one(s,'B3-Drawer-J35-Wrist-E03-15-20261214')for s in ('190342','190539','190640','190814')]
    return latest+previous
def seam(img):
    # Projected brown interior, before the beige drawer rim. Fixed overhead view only.
    widths=[]
    for x in (300,310,320):
        g=np.median(img[64:135,x-3:x+4],1)
        d=g[:,2]-g[:,0]
        for cut in (24,27,30):
            idx=np.where(d>cut)[0]
            widths.append(0 if not len(idx) else int(len(idx[:next((k+1 for k,j in enumerate(np.diff(idx)) if j>2),len(idx))])))
    return [int(np.percentile(widths,q)) for q in [10,50,90]]
def motor_anomalies(station,files):
    import struct
    output=[]
    base=station.parents[1]/'diagnostics/piper_passive_autoreconnect'
    for j in [1,2,5]:
        f=files[j]
        d=read(f.with_suffix('')/'pika_motor_history.json')
        q=d['rows']
        ix=min(range(len(q)),key=lambda k:q[k][1])
        t0=q[ix][0]
        file=base/('frames-%08d.bin'%(510 if j in [1,2] else 511))
        events=[]
        for w,t,i,meta,payload in struct.iter_unpack('<QQII8s',file.read_bytes()):
            if i!=0x2a8 or abs(t-t0)>160_000_000:continue
            p,cur,status,_=struct.unpack('>ihBB',payload)
            events.append([r((t-t0)*1e-6),p,cur,status])
        assert len(events)>50
        def simple(k):
            e=q[k]
            return [r((e[0]-t0)*1e-6),r(e[1]),e[2],e[3],e[4],e[5]]
        near=min(events,key=lambda a:abs(a[0]))
        output.append(dict(index=j+1,file=digest(file),status_at_min=near,raw_min=min(events,key=lambda a:a[1]),
          raw_max=max(events,key=lambda a:a[1]),negative_samples=sum(e[1]<0 for e in events),
          neg_usb=sum(e[1]<0 for e in q),usb=[simple(k) for k in range(max(0,ix-3),min(len(q),ix+3))],
          stop_after_ms=r((d['stop_ns']-t0)*1e-6)))
    return output

def episode(f,index):
    a,b,c=get(f)
    d=f.with_suffix('')
    h=read(d/'pika_motor_history.json')
    rows_m=h['rows']
    stop=h['stop_ns']
    assert len(c)==len(b) and '已收到从臂 STOP 反馈' in a[-1]['detail']
    n=len(b)
    st=wall(a[0],b[0])
    q=np.array([z['q'] for z in c])
    times=np.array([(z['stamp']-b[0]['stamp'])*1e-9 for z in b])
    mm=q[:,6]
    ma=np.array([z['gripper_at_image']['current_ma']for z in b])
    goal=[z['pika_target_mm'] for z in b]
    closed=5 if index<=11 else 15
    assert a[0]['policy']['gripper_close_mm']==closed
    assert all(v['plan']['jaw_intent'] in ['CLOSE','OPEN','HOLD','RELEASE'] for v in c)
    assert all(goal[j]==(closed if v['plan']['jaw_intent'] in ['CLOSE','HOLD'] else 55) for j,v in enumerate(c))
    steps=[j for j,z in enumerate(b) if z['pika_write_sent']]
    assert steps==[j for j in range(n) if not j or goal[j]!=goal[j-1]]
    def at(j):return r(times[j])
    def first(test,lo=0,hi=n):return next((k for k in range(lo,hi) if test(k)),None)
    k=first(lambda j:goal[j]==closed)
    rel=first(lambda j:goal[j]==55,k+1) if k is not None else None
    # Scan every fourth real image as well as the final one. Opaque fingers and the
    # pale interior can obscure the measured band. Review paired images by eye.
    g=[]
    for j in sorted(set(range(0,n,4))|{n-1}):
        im=cv2.imread(str(d/c[j]['images']['scene']))
        g.append([j,seam(im)[1]])
    open_at=next((j for l,(j,w) in enumerate(g[:-2]) if min(v[1] for v in g[l:l+3])>=10),None)
    def ms(t):return r((t-b[0]['mono_ns'])*1e-9)
    item=dict(index=index,clock=st,mm=closed,n=n,end=a[-1]['detail'],duration=ms(stop),profile=f.name.split('_',3)[3][:-6],
        log_sha=digest(f),inputs_sha=digest(d/'inputs.jsonl'),motor_sha=digest(d/'pika_motor_history.json'),
        motor_count=len(rows_m),coverage=[ms(y[0]) for y in (rows_m[0],rows_m[-1])],
        minimum_raw_mm=r(min(z[1] for z in rows_m)),minimum_image_mm=r(min(mm)),
        final_mm=r(mm[-1]),max_gap_ms=r(np.diff(times).max()*1000),
        max_band=max(z[1] for z in g),max_band_step=max(g,key=lambda z:z[1])[0]+1,
        band_end=g[-1][1],first_band_step=None if open_at is None else open_at+1,
        first_band_s=None if open_at is None else at(open_at),
        retry=[i+1 for i,z in enumerate(c) if z['plan']['grasp'].get('retry')],
        changes=[[j+1,r(goal[j])]for j in steps],n_after_close=max(0,len(steps)-2),
        first_close=None if k is None else k+1,first_open=None if rel is None else rel+1,
        last_intent=c[-1]['plan']['jaw_intent'],camera_gaps={})
    for role in ['external','wrist']:
        seq=[v['cameras'][role]['sequence']for v in c]
        fm=d/('camera_timing_'+role+'.jsonl')
        if fm.exists():
            sel=[v for v in rows(fm) if v['kind']=='frame' and seq[0]<=v['sequence']<=seq[-1]]
            ns=[v.get('device_frame_counter')for v in sel]
            diff=[v-u-1 for u,v in zip(ns,ns[1:]) if u is not None and v is not None]
            item['camera_gaps'][role]=[sum(max(x,0) for x in diff),sum(v is None for v in ns),int(max(np.diff(seq)))]
    if k is None:return item
    def usb(j):return b[j]['pika_17_dispatch']['usb_written_ns']
    t0=(usb(k)-b[0]['stamp'])*1e-9
    stp=rel or n
    ix=np.flatnonzero((times-t0>=.75)&(times-t0<=1.20)&(np.arange(n)<stp))
    rel_full=first(lambda j:mm[j]>=50,rel) if rel else None
    tail=[j for j in steps if rel is not None and j>=rel]
    # Measure how many times an opening command is immediately superseded
    # at a new post-policy chunk. Use actual dispatch times for pulse lengths.
    pulses=[]
    for u,v in zip(tail,tail[1:]):
        if goal[u]!=55:continue
        before,after=c[v-1]['plan'],c[v]['plan']
        pulses.append([u+1,v+1,r((usb(v)-usb(u))*1e-6),before['offset'],after['offset'],
            after['recomputed'],after['policy_stage'],before['jaw_intent'],after['jaw_intent']])
    item['pulses']=pulses
    item['post_blocks']=[''.join(x[0] for x in z['plan']['jaw_plan']) for z in c[k:] if z['plan']['policy_stage']=='post' and z['plan']['recomputed']]
    item['example_chunk']=[c[j]['plan']['jaw_plan'] for j in (rel,tail[1])] if len(tail)>1 else []
    item['first_release_from_opening_s']=r(times[rel]-times[open_at]) if rel and open_at else None
    item['post_open_no_release_s']=r(times[-1]-times[open_at]) if not rel and open_at else None
    item['ms_usb_to_wide']=r(1e-6*(b[rel_full]['stamp']-usb(rel))) if rel_full else None
    last_closing=next((j for j in reversed(steps) if goal[j]==closed),k)
    stable=first(lambda j:np.min(mm[j:j+6])>=50,last_closing,n-5)
    item.update(stable_step=stable+1 if stable else None,
        grip_window=[r(np.median(mm[ix])),r(np.median(abs(ma[ix])))] if len(ix) else None)
    return item

def main(station):
    paths=select(station)
    episodes=[episode(f,i+1) for i,f in enumerate(paths)]
    return dict(episodes=episodes,negative=motor_anomalies(station,paths))

def compact(data):
    # Keep per-episode outcomes and summaries only. Do not export image,
    # joint, action or bus streams.
    keys = """index clock mm n duration profile log_sha inputs_sha motor_sha
        max_gap_ms max_band band_end first_band_step first_band_s first_close
        first_open final_mm stable_step n_after_close grip_window last_intent
        first_release_from_opening_s post_open_no_release_s ms_usb_to_wide
        camera_gaps retry minimum_raw_mm minimum_image_mm""".split()
    runs = []
    for e in data['episodes']:
        out = {k: e.get(k) for k in keys}
        out['stop_ack'] = '已收到从臂 STOP 反馈' in e['end']
        out['stop'] = 'width' if '开度超出' in e['end'] else 'operator'
        pulses = e.get('pulses', [])
        out['reversals'] = len(pulses)
        out['new_post_hold'] = sum(p[4:] == [0, True, 'post', 'RELEASE', 'HOLD'] for p in pulses)
        out['pulse_ms_range'] = [min(p[2] for p in pulses), max(p[2] for p in pulses)] if pulses else None
        out['terminal_blocks_hold_only'] = e.get('post_blocks', [])[-3:] == ['HHHHHHHH'] * 3
        if e['index'] == 7:
            out['example_blocks'] = [''.join(i[0] for i in z) for z in e['example_chunk']]
            out['example_steps'] = pulses[0][:2]
        runs.append(out)
    errors = []
    for e in data['negative']:
        errors.append(dict(index=e['index'], bus_file_sha=e['file'], negative_usb=e['neg_usb'],
            negative_bus=e['negative_samples'], stop_after_min_ms=e['stop_after_ms'],
            bus_position_range=[e['raw_min'][1],e['raw_max'][1]],
            usb_before_mm=e['usb'][2][1],usb_after_mm=e['usb'][4][1] if len(e['usb'])>4 else None))
    return dict(runs=runs, anomalies=errors)

if __name__ == '__main__':
    print(json.dumps(compact(main(Path(sys.argv[1]))), indent=2))
