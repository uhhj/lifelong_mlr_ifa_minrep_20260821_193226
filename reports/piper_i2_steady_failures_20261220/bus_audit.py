"""Only previously archived records are read. No live bus or USB connections."""
from common_steady import *
frames=s.parent.parent/'diagnostics'/'piper_passive_autoreconnect'
dtype=np.dtype([('wall','<i8'),('time','<i8'),('cid','<u4'),('port','u1'),('size','u1'),('flags','<u2'),('data','u1',(8,))])
def readcan():
 return np.concatenate([np.fromfile(frames/('frames-%08d.bin'%k),dtype=dtype)for k in (729,730)])

def examine():
    d=readcan()
    assert np.all(np.diff(d['time'])>=0)
    files=[dict(part=k,sha=digest(frames/('frames-%08d.bin'%k)))for k in [729,730]]
    out=[]
    for i in range(5):
        b=Trial(i)
        tm=b.end['mono_ns'];ts=b.start_ns
        a=d[(d['time']>=ts)&(d['time']<tm+1.e9)]
        t=(a['time']-tm)/1.e6
        cmd=(a['cid']>=0x155)&(a['cid']<=0x157)
        err=(a['cid']&0x20000000)!=0
        j5=a[a['cid']==0x2a7];tt=(j5['time']-tm)/1.e6
        q5=np.frombuffer(j5['data'].tobytes(),'>i4').reshape(-1,2)[:,0]/1000
        assert np.all(np.diff(tt)>=0)
        # 0x2a7 carries joint feedback. Drive data are not interpreted as contact force.
        def pos(ms):
            h=np.flatnonzero(tt<=ms)[-1]
            return [rnd(tt[h],3),rnd(q5[h],3)]
        errtime=t[err]
        earlier=tt<0
        mask=earlier&(tt>-85)
        d5=np.diff(q5[mask])
        peak=np.argmin(d5)
        width=[b.m[-2,6],b.m[-1,6]]
        ix=b.inputs()
        after=[v for v in b.video if v['stamp']>b.a[-1]['stamp']]
        values=np.array([v['q'][6]for v in after if v.get('q')])
        gap=(b.mx[-1]-b.mx[-2])
        stopped='已收到从臂 STOP 反馈' in b.end['detail']
        state=a[(a['cid']==0x2a1)&(t<=0)]
        pieces=state['data'][:,0:4]
        assert len(pieces)
        status_changes=np.flatnonzero(np.any(pieces[1:]!=pieces[:-1],1))+1
        # Seek joint feedback and target samples independently around the same end timestamp.
        prev=t[a['cid']==0x2a5]
        mm=b.m[:,6]
        jexpected=np.degrees(b.u[:,4])
        band=((b.tm-b.tm[-1])>=-.145)
        vals=q5[mask]
        result=dict(t=TAGS[i],end=wall(b.wall_ns+tm-ts),n=b.n,ack=stopped,
          reason={'CAN 错误帧或无效消息':'can','现场结束执行':'manual','Pika 实测开度超出绝对范围':'jaw_bounds'}[b.end['detail'].split('；')[0]],first_error_ms=None if not len(errtime)else rnd(errtime[0],4),
          error_count_pre_end=int(np.sum(errtime<0)),error_count_start_to_1s=int(len(errtime)),
          statuses=[bytes(pieces[m]).hex()for m in [0,*status_changes]],
          last_j1_before_end_ms=rnd(prev[prev<0][-1],3),last_status_ms=rnd((state['time'][-1]-tm)/1e6,3),
          feedback_1s_after=int(np.sum(prev>=0)),command_frames=int(cmd.sum()),
          peak_negative_step_deg=rnd(d5[peak],4),peak_step_time_ms=rnd(tt[mask][peak+1],3),step_spacing_ms=rnd(np.diff(tt[mask])[peak],3),
          joint5_first_last=[pos(-75),pos(-5)],j5_minmax_85ms=rnd([min(vals),max(vals)],3),
          last_requested_j5=rnd(jexpected[-2:],4),j5_command_range_last145=rnd([min(jexpected[band]),max(jexpected[band])],3),
          usable_at_send=rnd([mm.min(),mm.max()],3),last_widths=rnd(width,3),later_image_widths=rnd(values,3),last_delta_mm=rnd(gap),
          no_full_motor_log=not (b.path.with_suffix('')/'pika_motor_history.json').exists(),
          age_90=rnd(np.percentile(b.age,90),3),age_100=int((b.age>100).sum()),
          last_j5_feedback_ages_ms=rnd([(b.end['mono_ns']-t0['measured_at_send_ns']['joint_last_ns'])/1.e6 for t0 in b.a[-2:]],3))
        out.append(result)
    return dict(layout='<QQIBBH8s',records=out,bus_sha=files,runner=digest(s/'runner.py'),mapping=digest(s/'bus.py'))
if __name__=='__main__':show(examine())
