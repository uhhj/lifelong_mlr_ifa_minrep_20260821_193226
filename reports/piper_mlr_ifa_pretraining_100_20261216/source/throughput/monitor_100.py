"""Supervise only the in-progress MLR+IFA 100-epoch run. No system changes."""
import os,sys,hashlib,json,time,subprocess,fcntl,datetime,re,traceback
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parent
data=base/'monitor_100'
data.mkdir(exist_ok=True)
py=Path.home()/'miniconda3/envs/VLANeXt/bin/python'
runtime='throughput/resume_guarded.py'
verified='a94ecae529490c487f057791de617a6e71d85f7e8dd4786a83a76b0208b708e6'
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def read(path):return json.loads(path.read_bytes())
def readp(name):
    try:return read(root/name)
    except (FileNotFoundError,ValueError):return {}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(name,d):
    tmp=data/(name+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False)+'\n')
    os.replace(tmp,data/name)
def event(kind,**kw):
    with (data/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=now(),event=kind,**kw),ensure_ascii=False)+'\n')
def mem():
    return int(next(t.split()[1] for t in Path('/proc/meminfo').read_text().splitlines() if t.startswith('MemAvailable:')))//1024
def shell(args):
    try:return subprocess.run(args,capture_output=True,text=True,errors='replace',timeout=12).stdout
    except (OSError,subprocess.SubprocessError):return ''
def freegpu():
    s=shell(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'])
    return int(s.splitlines()[0]) if s and s.splitlines()[0].isdigit() else -1
def command(pid):
    try:
        p=Path('/proc')/str(pid)
        if (p/'cwd').resolve()!=root:return False
        return (p/'cmdline').read_bytes().split(b'\0')[1:5]==[b'-B',b'-u',runtime.encode(),b'--resume']
    except OSError:return False
def children(pid):
    try:
        pp=Path('/proc')/str(pid)/'task'/str(pid)/'children'
        return {int(t) for t in pp.read_text().split() if (Path('/proc')/t/'comm').read_text().strip()=='pt_data_worker'}
    except (OSError,ValueError):return set()
def tail(f,n=2000):
    try:
        with f.open('rb') as h:h.seek(max(0,f.stat().st_size-n));return h.read().decode(errors='replace')
    except OSError:return ''
def reason(pid,workers,log,when):
    since='@'+str(max(1,int(when)-6))
    endlog=tail(log,8000)
    ids=[str(pid)]
    if re.search(r'DataLoader worker|worker \(pid',endlog,re.I):
        ids.extend(str(x) for x in workers if re.search(r'\b'+str(x)+r'\b',endlog))
        ids.extend(re.findall(r'worker \(pid[ :]+(\d+)\) (?:is killed by signal|exited unexpectedly)',endlog,re.I))
    query=['journalctl','--since',since,'--no-pager','-o','short-iso','-n','220']
    pattern=r'(?:sending SIG(?:TERM|KILL) to process |[Kk]illed process |[Oo][Oo][Mm]-kill:.*pid=)('+'|'.join(ids)+r')\b'
    for arg in (['-u','earlyoom'],['-k']):
        for line in reversed(shell(query+arg).splitlines()):
            if re.search(pattern,line):return line[-450:]
    for line in reversed(endlog.splitlines()):
        if re.search(r'CUDA out of memory|OutOfMemoryError|^MemoryError\b|Cannot allocate memory|DefaultCPUAllocator: can.t allocate memory|CUBLAS_STATUS_ALLOC_FAILED|std::bad_alloc|Unable to allocate .* for an array',line,re.I):
            return line[:420]
    return ''
def finished():
    result=readp('finished.json')
    if not result:return False
    history=read(root/'history.json')
    assert result['phase']=='complete' and result['updates']==269600 and result['epochs']==100 and result['final_epoch_index']==99
    assert len(history)==100 and all(r['epoch']==i+1 and r['updates']==2696*(i+1) for i,r in enumerate(history))
    assert sha(root/'ep099.pt')==result['final_sha']
    event('verified_finished',result=result);return True
def status(phase,**kw):
    write('state.json',dict(at=now(),phase=phase,supervisor=os.getpid(),trainer=pid,log=log.name,auto_restarts=count,memory_mib=mem(),progress=readp('progress.json'),**kw))
def spawn():
    with (root/'train.lock').open('a') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return None
        if (root/'finished.json').exists():return None
        assert (root/'resume.pt').stat().st_size>0
        assert sha(root/runtime)==verified
        cfg=read(root/'run_config.json')
        assert cfg['total_steps']==269600 and all(sha(root/k)==v for k,v in cfg['implementation'].items())
        tag='mlr100auto_'+str(time.time_ns())
        target=root/(tag+'.log')
        checkpoint=(root/'resume.pt').stat()
        event('resume_request',prior=pid,source='resume.pt',checkpoint_mtime=checkpoint.st_mtime,checkpoint_bytes=checkpoint.st_size,log=target.name)
        with target.open('x') as out:
            # The process takes train.lock itself and restores all optimizer and RNG state.
            fcntl.flock(f.fileno(),fcntl.LOCK_UN)
            p=subprocess.Popen([str(py),'-B','-u',runtime,'--resume'],cwd=root,stdin=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,stdout=out,start_new_session=True)
        (root/(tag+'.pid')).write_text(str(p.pid))
        event('started',pid=p.pid,log=target.name)
        return p,target
def main():
    global pid,count,log
    p=None;last_restart=0;repeats=0
    event('supervision_began',supervisor=os.getpid(),pid=pid,log=log.name)
    while True:
        workers=set();recorded=False;active_at=time.time();last_tick=0
        while (p is not None and p.poll() is None) or (p is None and command(pid)):
            active_at=time.time()
            if active_at-last_tick>=12:
                workers.update(children(pid))
                r=readp('active_runtime.json')
                if r.get('pid')==pid and not recorded:
                    event('restored',pid=pid,update=r['resumed_from'],images=r.get('images'));recorded=True
                status('running' if recorded else 'loading')
                last_tick=active_at
            time.sleep(4)
        if finished():status('complete');return
        if p is None and not recorded:
            active_at=min(active_at,log.stat().st_mtime)
        why=''
        for i in range(3):
            time.sleep(2 if i==0 else 5)
            why=reason(pid,workers,log,active_at-60)
            if why:break
        if not why:
            event('exit_requires_review',pid=pid,code=p.returncode if p else None,last=tail(log,600))
            status('review');return
        event('memory_interruption',pid=pid,evidence=why,progress=readp('progress.json'))
        repeats=repeats+1 if time.time()-last_restart<300 else 0
        wait=min(240,15*2**min(4,repeats))
        ready_at=time.time()+wait;streak=0
        while True:
            if finished():status('complete');return
            gpu=freegpu()
            streak=streak+1 if mem()>=5650 and gpu>=3000 else 0
            status('waiting_for_memory',gpu_free_mib=gpu,evidence=why,backoff_s=wait)
            if streak>=2 and time.time()>=ready_at:
                started=spawn()
                if started:
                    p,log=started;pid=p.pid;count+=1;last_restart=time.time()
                    break
            time.sleep(10)
if __name__=='__main__':
    with (data/'watch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=int(sys.argv[1]);log=root/Path(sys.argv[2]).name;count=0
        assert (log.with_suffix('.pid')).read_text().strip()==str(pid) and log.exists()
        try:main()
        except Exception:
            event('watch_error',detail=traceback.format_exc()[-900:]);status('review');raise
