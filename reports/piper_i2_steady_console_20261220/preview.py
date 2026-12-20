"""Use the standard console in a withdrawn window and end the preview without arming."""
from stage import *
import tkinter as tk, time, math, statistics
from collections import Counter

def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x]
def metrics(seq):
    a=sorted(seq)
    q=lambda f:round(a[round((len(a)-1)*f)],3)
    return [q(f)for f in (0,.5,.95,1)]
def inspect(s,log):
    data=rows(log)
    src=log.with_suffix('')/'inputs.jsonl'
    assert data[0]['event']=='preview' and data[0]['task']==ID and data[0]['policy']==check_base(s)
    assert data[-1]['event']=='end' and data[-1]['outcome']=='preview'
    assert not any(v.get('sent') or v.get('pika_write_sent') or v.get('event','').startswith('start') for v in data)
    pred=[r for r in data if r.get('event')=='prediction']
    assert all(r['mode']=='preview' and r['full']for r in pred)
    assert all(len(r['q'])==len(r['p'])==7 and all(math.isfinite(v)for v in r['q']+r['p']) for r in pred)
    assert pred and all(r['pika_target_mm'] in (5,30,55) for r in pred)
    windows=rows(src)
    by={w['stamp']:w for w in windows}
    skews=[];gaps=Counter()
    for r in pred:
        w=by[r['stamp']]
        assert w['mode_at_query']=='preview' and w['plan']['ready'] and len(w['window'])==8
        assert w['plan']['history']==8 and len(w['plan']['state_rows'])==8 and not w['plan']['missing_state_indices']
        assert w['plan']['policy_stage']=='MLR+IFA I2 A23'
        assert w['plan']['jaw_goal_mm']==r['p'][6]
        assert w['plan']['incremental_epoch']==15
        for role in ('external','wrist'):
            a=[q['cameras'][role]['sequence'] for q in w['window']]
            gaps[role]+=int(a!=list(range(a[0],a[0]+8)))
        cameras=w['window'][-1]['cameras']
        skews.append(abs(cameras['external']['host_monotonic_ns']-cameras['wrist']['host_monotonic_ns'])/1e6)
    lat=[(r['mono_ns']-r['stamp'])/1e6 for r in pred]
    span=(pred[-1]['stamp']-pred[0]['stamp'])*1.e-9
    preview=log.with_suffix('')/'preview.jpg'
    assert preview.exists() and preview.stat().st_size>0
    obs=[v['q'][6]for v in pred]
    return dict(n=len(pred),source_windows=len(windows),inputs=digest(src),archive=digest(log),
        events=dict(Counter(v['event']for v in data)),full_eight=len(pred),gaps=dict(gaps),
        targets=dict(Counter(int(r['pika_target_mm'])for r in pred)),duration=round(span,3),
        hz=round((len(pred)-1)/span,2) if span else 0,age_ms=metrics(lat),pair_ms=metrics(skews),
        jaw_mm=metrics(obs),lag_over_150=sum(x>150 for x in lat),
        state='preview',result=data[-1]['detail'],hardware_commands=0)
def live(s,tag):
    sys.path.insert(0,str(s))
    import desktop
    assert desktop.HERE==s and check_entry(s)==44
    installed=read(ROOT/'installed.json')
    assert all_hash(s)=={**read(ROOT/'before.json'),**installed['changed']}
    assert read(ROOT/'installed_preview.json')['n']==994
    k=tk.Tk()
    k.withdraw()
    ui=desktop.Console(k)
    cfg=ui.profiles[ID]
    ui.task.set(cfg['task']+' '+cfg['label']);ui.choose_task()
    ui.model.set(cfg['family']);ui.choose_model()
    ui.version.set(cfg['version']);ui.selected()
    assert ui.mode=='idle' and ui.key==ID and ui.verified
    initial=time.monotonic()
    statuses=[]
    signals=[]
    commands=[]
    prior=ui.message
    route=ui.command
    def notice(msg):
        if msg.get('text') and (not statuses or statuses[-1]!=msg['text']):statuses.append(msg['text'])
        if msg.get('pred') is not None and msg.get('channels'):
            signals.append((time.monotonic(),bool(msg['ready']),msg['channels']))
        if msg.get('error'):print('preview message',msg['error'],flush=True)
        prior(msg)
    def note(op):
        commands.append(op)
        route(op)
    ui.message=notice
    ui.command=note
    images=set()
    folder=None
    ended=False
    ui.preview()
    try:
        while ui.proc is not None:
            k.update()
            if ui.directory:folder=ui.directory
            if ui.last_image:images.add(ui.last_image)
            now=time.monotonic()
            if not ended and ui.mode=='preview' and ((signals and now-signals[0][0]>=6)or now-initial>46):
                ui.finish('close');ended=True
            if now-initial>68:raise TimeoutError('preview has not returned')
            time.sleep(.008)
        print('status',ui.status.get(),statuses[-4:],len(signals),flush=True)
        assert ui.mode=='idle' and ui.proc is ui.link is None and not ui.unexpected_exit
        assert set(commands)=={'beat','close'} and commands.count('close')==1
        assert folder and folder.parent==WORK/'policy_runs' and folder.name.endswith(ID)
        assert len(images)>1 and signals
        diag=inspect(s,folder.with_suffix('.jsonl'))
        summary=dict(profile=ID,model=EXPECT,head=HEAD,log=folder.name,
          displays=len(signals),ready=sum(x[1]for x in signals),last_ready=signals[-1][1],
          channels=signals[-1][2],preview_updates=len(images),messages=list(dict.fromkeys(statuses))[-8:],
          operations=dict(Counter(commands)),first_data_s=round(signals[0][0]-initial,3),
          software=digest(Path(__file__)),closed=ended,**diag)
        record(ROOT/(tag+'.json'),summary)
        print('preview result',json.dumps(summary,ensure_ascii=False),flush=True)
    finally:
        if ui.mode=='preview' and ui.link is not None:ui.finish('close')
        k.destroy()
if __name__=='__main__':live(Path(sys.argv[1]).resolve(),sys.argv[2])
