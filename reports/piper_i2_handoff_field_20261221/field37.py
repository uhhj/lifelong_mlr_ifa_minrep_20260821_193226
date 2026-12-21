"""Read local, private outputs; return only event statistics, identifiers and hashes."""
from motion37 import *
import timing34 as old
def rounded(x):
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(tuple,np.ndarray,list)):return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):return round(float(x),6)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x
def digest_rows(verified):
    ss=both()
    for i,s in enumerate(ss[:2]):
        b=verified['traces'][i]
        assert [s.r[name]for name in ('sha','inputs','motor_hash')]==[b[k]for k in ('main','inputs','motor')]
        assert '已收到从臂 STOP' in s.r['final']['detail'] and s.r['policy']==verified['policy']
        assert s.r['profile']['duration']==30 and s.r['profile']['gripper_transport']=='pika_usb17'
    return [dict(start=s.r['wall'],main=s.r['sha'],inputs=s.r['inputs'],motor=s.r['motor_hash'],
        policy=s.r['policy'],n=s.n)for s in ss]
def replay_audit(db,i,s):
    rr=[arm[i] for arm in db]
    assert rr[0]['inputs']==rr[1]['inputs']
    assert all(u['gaps']==0 and [x['stamp']for x in u['rows']]==[d['stamp']for d in s.y]for u in rr)
    q,q0=[np.array([x['p']for x in r['rows']])for r in rr]
    assert np.array_equal(q,s.p) and np.array_equal(q[:,6],s.goal)
    assert all(m['owner']==s.arm[j] and m['mode']==s.mode[j] for j,m in enumerate(rr[0]['rows']))
    d=norm(fk(q0[:,:6])[0]-s.px)
    j=np.flatnonzero(np.any(q0[:,:6]!=q[:,:6],axis=1))
    assert np.array_equal(j,np.arange(s.o+1,s.ho)) and np.all(s.mode[j]=='opening')
    assert np.all([rr[1]['rows'][n]['owner']=='jointview' for n in j])
    assert s.mode[s.o]=='base' and s.core[s.o]==55 and s.y[s.ho]['plan']['handoff_natural']
    assert np.array_equal(q[:,6],q0[:,6])
    return dict(rgb_window_sha=rr[0]['inputs'],windows=len(q),gap_in_window=0,live_exact=len(q),
        jaw_matches=len(q),axes_differ=len(j),axes_first=j[0],axes_last=j[-1],axes_delta_mm_p50_max=np.percentile(d[j],[50,100]),
        after_transfer_identical=len(q)-s.ho,base_open_score=s.y[s.o]['plan']['handoff_logits'][0],
        natural_open=bool(s.y[s.ho]['plan']['handoff_natural']),bridge_exit_observed_mm=s.y[s.ho]['plan']['handoff_feedback_mm'])
def arrival(k,s,stop,z,raw):
    end_time=s.us[stop] if k!=3 else s.sec(s.r['final']['mono_ns'])
    a=anchors(k,s)[1]
    out={}
    for n in (90,95):
        limit=.01*n*z[stop]
        j=next(i for i in range(a+5,stop+1)if z[i]>=limit and np.isfinite(raw[i])and (raw[i-5:i+1]>=limit-1).sum()>=3)
        out[str(n)]=dict(frame=j,cam=s.cam[j],delay=end_time-s.cam[j])
    return out
def reports(k,s):
    a,c,o,h,p,l,r=anchors(k,s)
    raw,z=(smooth(k)if k<2 else old.smooth(k-1))
    def delay(j,mm,end):
        return next((s.g[x]-s.us[j]for x in range(j,end)if s.w[x]>=mm),None)
    def sec(i):return s.us[i]
    record=dict(start=s.month,n=s.n,duration=s.sec(s.r['final']['mono_ns']),first_handle_close=sec(a),
        final_handle_close=sec(c),time_to_retry=sec(c)-sec(a),final_gap=None,
        handle_open_s=None,transfer_s=None,grasp_s=None,place_s=None)
    record["arrival"]=arrival(k,s,(o or s.n-1),z,raw)
    if o is None:
        record.update(last_hold_s=record['duration']-sec(c),final_gap=np.nanmedian(z[-12:]))
        return record
    hand=sec(o)
    m=(s.cam>=hand+1.2)&(s.cam<hand+1.6)
    record.update(handle_open_s=hand,pull_before_open=hand-sec(c),hand_xyz=s.x[o],hand_mm=s.w[o],
        hand_response_1mm=delay(o,s.w[o]+1,p),hand_response_50mm=delay(o,50,p),handle_open_px=z[o],
        final_gap=np.nanmedian(z[m]),grasp_s=sec(p),grasp_xyz=s.x[p],hand_to_cube_s=sec(p)-hand,
        away_30mm_s=s.t[next(j for j in range(o,p) if norm(s.x[j]-s.x[o])>=30)]-hand)
    if h is not None:
        record.update(transfer_s=s.t[h],transfer_delay=s.t[h]-hand,transfer_width=s.w[h],transfer_px=z[h])
    if l is None:return record
    dt=sec(r)-sec(l)
    assert s.goal[p]==30 and s.goal[l]==55
    assert s.us[l]>0 and s.us[r]>0
    record.update(place_s=sec(l),carry_time=sec(l)-sec(p),reclose_s=sec(r),reclose_goal=s.goal[r],
        open_span=dt,release_mm=s.w[l],width_at_reclose=s.w[r],release_xyz=s.x[l],reclose_xyz=s.x[r],
        offset_from_handle=s.x[l]-s.x[o],release_to_close=s.x[r]-s.x[l],width_50=delay(l,50,r),
        width_1=delay(l,s.w[l]+1,r),max_mm_during=np.max(s.w[l:r]),delta500=s.x[np.searchsorted(s.t,sec(l)+.50)]-s.x[l])
    if k>=2:return record
    motor=np.asarray(s.r['motor']['rows'])
    ts=s.sec(motor[:,0]);sel=(ts>=sec(l))&(ts<sec(r));m=motor[sel]
    assert ts[0]<sec(l)-.45 and ts[-1]>sec(r)
    assert np.all(s.goal[l:r]==55)and np.all(s.goal[r:]==30) and s.arm[l]=='settle_held'
    assert s.y[l]['usb']['sent_mm']==55 and s.y[r]['usb']['sent_mm']==30
    assert not any(v['pika_write_sent']for v in s.y[l+1:r])
    assert s.sw[l:,2].min()>.99 and (s.arm[l:]=='settle_held').all()
    v=s.px-s.fx
    z=s.ux-s.x
    record.update(positive_X_while_open=(v[l:r,0]>0).sum(),median_predicted_step_open=np.median(v[l:r],axis=0),
        positive_sent_X_while_open=(z[l:r,0]>0).sum(),stage6_while_open=(s.phase[l:r]==6).sum(),
        postclose_n=s.n-1-r,positive_X_postclose=(v[r:-1,0]>0).sum(),negative_Z_postclose=(v[r:-1,2]<0).sum(),
        sustain_weight_min=s.sw[l:,2].min())
    record.update(open_n=r-l,motor_n=len(m),motor_minmax_mm=np.percentile(m[:,1],[0,100]),
        motor_ma=np.percentile(m[:,4],[0,50,100]),status_count=np.unique(m[:,5]).size,
        ma_500ms_before=np.median(motor[(ts>=sec(l)-.5)&(ts<sec(l)),4]),
        max_abs_speed_raw=np.max(abs(m[:,3])),width_end=s.w[-1],end_xyz=s.x[-1],
        after_release=s.x[-1]-s.x[l],after_reclose=s.x[-1]-s.x[r],ma_end_at_image=s.ma[-1],
        ownership=s.arm[l],sustain_weight=s.sw[l,2],jaw_at_open=s.jaw[l],jaw_at_close=s.jaw[r],
        refresh_count=sum(v['m5_open_event']=='refresh'for v in s.y[l:]),phase_reclose=s.phase[r],
        blend_before_open=s.y[l-1]['plan']['pick4_blend'],
        seconds_to_first_90pct=s.t[next(i for i in range(p,l) if s.y[i]['plan']['pick4_blend']>=.9)]-sec(p),
        goal_edges=len(s.ch),observed_width_extrema=np.percentile(s.w,[0,100]),stop_acknowledged=True)
    return record
def rim(k,s,data):
    p=anchors(k,s)[4]
    sel=np.flatnonzero((s.t>=s.t[p]-.6)&(s.t<s.t[p]+.4))
    ids=np.array([j[0]for j in data['rows']])
    assert np.array_equal(ids,sel)
    v=np.array([j[1]for j in data['rows']])
    x=v[:,:,0]
    t=s.cam[ids]
    assert (v[:,:,1]>10).all() and (np.diff(t)>0).all()
    z=x-np.stack([np.polyval(np.polyfit(t,y,1),t)for y in x.T],axis=1)
    sig=np.median(z,axis=1)
    return dict(n=len(t),source=data['source'],strip_sd=np.std(z,axis=0),strip_ptp=np.ptp(z,axis=0),
        rms_px=np.std(sig),ptp_px=np.ptp(sig),min_contrast=v[:,:,1].min(),peak_Hz_rms_px=spectrum(sig,t,t[0],t[-1]))
def vibration(k,s,fb):
    a,c,o,h,p,l,r=anchors(k,s)
    ph=phases(k,s)
    ph={n:ph[n] for n in ('approach','initialPull','bridge','toCube','lift','liftCarry3s','place2s')if n in ph}
    def p95(x):return np.round(np.percentile(x,[50,95]),3)
    if p is not None:
        ph['aroundClose']=(s.t[p]-.60,s.t[p]+.40)
    res=score(s.x,s.t,ph)
    out=dict(episode=s.month,stages={})
    if k<2:
        v=fb[k]
        assert v['start']==s.t0
        t,x,q=can_feedback(v)
        assert np.all(np.diff(t)>0)
        a0=np.array([s.sec(b['measured_at_send_ns']['joint_first_ns'])for b in s.y])
        idx=np.argmin(abs(t[:,None]-a0),axis=0)
        assert np.max(abs(t[idx]-a0))<.0001 and np.allclose(s.a[:,:6],q[idx],atol=1.e-7,rtol=0.)
        stat=score(x,t,ph)
        freq=np.diff(t)*1000
        age=np.array([1e-6*(b['measured_at_send_ns']['joint_last_ns']-b['state_times'][-1]['joint_last_ns'])for b in s.y])
        out.update(passive_hash=v['digest'],passive_pairs=len(t),matches=len(idx),passive_can_error_frames=v['errors'],
            passive_interval_ms=np.percentile(freq,[0,50,100]),crosscheck_max_ms=np.max(abs(t[idx]-a0))*1000,
            gaps_over_60ms=s.t[np.flatnonzero(np.diff(s.t)>.06)+1],max_step_ms=np.diff(s.t).max()*1000)
    for name,(t0,t1) in ph.items():
        ix=(s.t>=t0)&(s.t<t1)
        stage=dict(motion_mm=res[name][0],p95_mm=res[name][1],peak_mm=res[name][2],peak_time=res[name][3],
            input_to_row_ms=p95((s.t-s.cam)[ix]*1000),period_ms=p95(np.diff(s.t[ix])*1e3))
        if name in ('approach','toCube','liftCarry3s','aroundClose'):
            stage.update(peak_Hz_rms_X=spectrum(s.x[:,0],s.t,t0,t1),
               sent_X=spectrum(s.ux[:,0],s.t,t0,t1),model_X=spectrum(s.px[:,0],s.t,t0,t1),
               model_increment_X=spectrum((s.px-s.fx)[:,0],s.t,t0,t1))
        if name in ('aroundClose','liftCarry3s'):
            stage['displacement']=transfer_audit(s,t0,t1)
        if k<2:
            stage.update(passive_motion_mm=stat[name][0],joint_age_ms=p95(age[ix]),
                input_to_prediction_ms=p95(s.pms[ix]),after_prediction_ms=p95((s.ms-s.pms)[ix]))
            if name in ('aroundClose','liftCarry3s','toCube'):
                stage.update(passive_X=spectrum(x[:,0],t,t0,t1),passive_j5=spectrum(np.rad2deg(q[:,4]),t,t0,t1))
        out['stages'][name]=stage
    return out
def analysis(verified):
    db=unpack('replay');fb=unpack('feedback')
    ss=both()
    cases=[reports(k,s)for k,s in enumerate(ss)]
    reps=[replay_audit(db,k,s)for k,s in enumerate(ss[:2])]
    vibes=[vibration(k,s,fb)for k,s in enumerate(ss)]
    for k,r in zip([0,1,2,4],private("optic")):
        vibes[k]["pink_rim"]=rim(k,ss[k],r)
    meta=digest_rows(verified)
    for k,b in enumerate(meta[:2]):
        b.update(queries=ss[k].r['queries'],scene_sha=gapdb[k]['hash'])
    return rounded(dict(field=dict(episodes=cases,paired=reps),sources=meta,vibration=vibes))
if __name__=='__main__':
    v=json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(analysis(v),allow_nan=False,ensure_ascii=False))
