"""Sequential, resumable, isolated training and validation. No station I/O except archive reads."""
from pathlib import Path
import datetime,fcntl,sys,os,subprocess,json,hashlib,traceback
run,subset,out,station,f1,f2=map(Path,sys.argv[1:7])
code=out/'code'
lock=(out/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    q=p.with_suffix('.stage')
    q.write_text(json.dumps(x,allow_nan=False,indent=2)+'\n')
    q.replace(p)
def note(stage,**kw):
    r=dict(stage=stage,at=now(),pid=os.getpid(),**kw)
    print(json.dumps(r),flush=True);save(out/'progress.json',r)
def job(name):
    with (out/(name+'.log')).open('ab') as log:
        p=subprocess.Popen([sys.executable,'-B','-u',str(code/'eef4train.py'),*sys.argv[1:7],name],cwd=code,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        note(name,child=p.pid)
        if p.wait()!=0:raise RuntimeError(name+' failed')
def main():
    pre=read(out/'preflight.json');assert pre['verified']
    assert pre['protocol']['imagenet']=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    if not (out/'smoke_pass.json').exists():
        for g in 'ABCD':
            job('smoke'+g)
        records={g:read(out/'smoke'/(g+'.json')) for g in 'ABCD'}
        assert len({a['rows'] for a in records.values()})==1
        assert records['D']['feedback_max_change']==records['D']['previous_max_change']==0
        save(out/'smoke_pass.json',dict(protocol=pre['protocol'],records=records,eval_sha=sha(code/'eef4eval.py'),at=now()))
    sm=read(out/'smoke_pass.json')
    assert sm['protocol']==pre['protocol'] and sm['eval_sha']==sha(code/'eef4eval.py')
    for g in 'ABCD':
        path=out/g
        if not (path/'status.json').exists() or read(path/'status.json')['stage']!='complete':
            job('train'+g)
        r=read(path/'status.json')
        assert r['stage']=='complete' and r['steps']==16050
        assert [x['rows'] for x in read(path/'history.json')]==pre['epoch_rows']
        if not (path/'selection.json').exists():job('val'+g)
    picks={g:sha(out/g/'selection.json') for g in 'ABCD'}
    fp=out/'selection_lock.json'
    if fp.exists():assert read(fp)==picks
    else:save(fp,picks)
    for g in 'ABCD':
        if not (out/g/'acceptance.json').exists():job('test'+g)
    note('verify')
    assert all(sha(run/'cache'/k)==v for k,v in pre['source'].items())
    assert all(sha(subset/k)==v for k,v in read(subset/'hashes.json').items())
    assert [sha(f1),sha(f2)]==pre['protocol']['archives']
    report={}
    for g in 'ABCD':
        r=read(out/g/'acceptance.json')
        assert r['selected']['weight']==read(out/g/'selection.json')['weight']
        assert r['epoch50']['epoch']==50
        report[g]={}
        for k,v in r.items():
            assert v['summary']['episodes']==8 and v['summary']['windows']==1343
            report[g][k]={n:x for n,x in v.items() if n!='outcomes'}
    save(out/'comparison.json',report)
    note('complete',sha=sha(out/'comparison.json'))
try:main()
except Exception as exc:
    traceback.print_exc()
    note('failed',reason=repr(exc),last=read(out/'progress.json').get('stage') if (out/'progress.json').exists() else 'startup')
    raise
