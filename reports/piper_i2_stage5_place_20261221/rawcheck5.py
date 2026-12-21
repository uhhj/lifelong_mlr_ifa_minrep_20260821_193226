"""Recheck the channels of the fifty source examples, without touching their files."""
from stage5 import *
def raw():
    init();state()
    stats=[];fkeys=set();nz=0;gr=0;total=0;sig=hashlib.sha256()
    for row in items('train'):
        r=(W/'recordings'/row['episode_id'])
        path=r/'alignment.jsonl';s=read(r/'episode_summary.json')
        assert s['task']=='I2'and s['outcome']=='success'
        n=0;valid=0
        for line in path.open('rb'):
            if not line.strip():continue
            sig.update(line)
            d=json.loads(line)
            n+=1
            a=d.get('feedback')
            if a:
                fkeys.update(a)
                nz+=int(any(('current'in k.lower()or 'effort'in k.lower())for k in a))
                valid+=int('gripper_mm'in a)
        gr+=int(any(x.is_file()for x in (r/'episode0'/'gripper').rglob('*')))
        assert n>=row['stop']-row['start'] and valid>0
        stats.append([n,valid]);total+=n
    v=dict(episodes=len(stats),raw=total,with_mm=int(np.sum(stats,0)[1]),feedback_keys=sorted(fkeys),with_current_or_effort=nz,with_gripper_files=gr,sha=sig.hexdigest())
    emit(v);out('rawcheck',v)
if __name__=='__main__':raw()
