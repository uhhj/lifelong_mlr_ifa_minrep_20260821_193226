"""Run I1 v3 smoke, B, C, validation selection, held-out verification and offline P0 replay."""
import fcntl, hashlib, json, os, subprocess, sys, time, traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
root=Path(sys.argv[1]).resolve(strict=True)
code=root/'code'
station=root.parent.parent/'agilex_data_tools/piper_test_console_pika_b1_full_v1'
lock=(root/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def note(stage,**extra):
    row=dict(stage=stage,at=now(),**extra)
    p=root/'progress.partial'
    p.write_text(json.dumps(row))
    p.replace(root/'progress.json')
    print(json.dumps(row),flush=True)
def run(label,*args):
    with (root/(label+'.log')).open('ab') as f:
        proc=subprocess.Popen([sys.executable,'-B','-u',*map(str,args)],cwd=code,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
        note(label,child=proc.pid)
        ret=proc.wait()
    if ret:raise RuntimeError(f"{label} exited {ret}")
def main():
    if not (root/'preflight.json').exists():
        pid=int((root/'build.pid').read_text())
        note('preparing',builder=pid)
        while not (root/'preflight.json').exists():
            status=Path(f'/proc/{pid}/stat')
            if not status.is_file() or status.read_text().split()[2]=='Z':
                if not (root/'preflight.json').exists():raise RuntimeError('Data preparation exited without receipt')
                break
            time.sleep(6)
    receipt=read(root/'preflight.json')
    assert receipt['index_verified'] and receipt['new_single_window_counts']==dict(train=10292,val=1436,test=1343)
    assert receipt['startup_support_by_blocks']==dict(train=[49,48,45,45,44],val=[7,6,6,6,6],test=[8,8,8,8,8])
    smoke=root/'smoke_pass.json'
    if not smoke.exists() or read(smoke)['trainer']!=sha(code/'train_v3.py'):
        run('smoke_run','train_v3.py',root,'smoke')
    assert read(smoke)['stage']=='passed'
    for g in ('B','C'):
        status=root/g/'status.json'
        if not status.exists() or read(status)['stage']!='complete':
            run(g+'_train','train_v3.py',root,g)
        st=read(status)
        assert st['stage']=='complete' and st['epochs']==50 and st['steps']==16050 and len(st['ema_sha256'])==10
    for g in 'ABC':
        if not (root/g/'selection.json').is_file():
            run('select_'+g,'evaluate_v3.py',root,g)
    for g in 'ABC':
        if not (root/g/'acceptance.json').is_file():
            run('accept_'+g,'evaluate_v3.py',root,g,'--final')
        ep=read(root/g/'selection.json')['selected_epoch']
        if not (root/g/'p0.json').is_file():
            run('p0_'+g,'p0_v3.py',root,station,g,ep)
    note('verify_originals')
    prior=root.parent/'i1_ode_state_20261207'
    old=read(root/'before.json')
    for group,files in old.items():
        for name,digest in files.items():
            assert sha(prior/group/name)==digest
    for name,digest in receipt['cache_sha256'].items():
        assert sha(root/'cache'/name)==digest
        if name not in ('prefix.npy','startup.json'):assert sha(prior/'cache'/name)==digest
    note('complete',original_models=sum(len(v) for v in old.values()),cache_verified=True)
try:
    main()
except BaseException as exc:
    note('failed',error=repr(exc)[-350:])
    traceback.print_exc()
    sys.exit(1)
