"""Use existing training and field records only. Output contains aggregate metrics and file hashes."""
from pathlib import Path
import json, hashlib, datetime, collections, sys
from extract import SOURCES
tools_dir,s,logs=map(Path,sys.argv[1:])
root=tools_dir/'offline_training'
inc=root/'incremental_i2_original_20261217'
training=root/'i2_stage5_place_20261221'
job=root/'i2_quiet_console_20261221'
target39='I2-MLR-IFA-E15-Quiet2100-20261221'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def report(d,name):return rd(d/(name+'.json'))
def cleanmap(p):return {str(q.relative_to(p)):sha(q)for q in p.rglob('*') if q.is_file() and q.suffix in ['.py','.json'] and '__pycache__'not in q.parts}
def paths40(i):
    p,=logs.glob(SOURCES[i-1]+'_*I2-*.jsonl')
    return p
def data40(i):
    p=paths40(i)
    a=[json.loads(l)for l in p.open('rb')if l.strip()]
    t=next(z for z in a if z['event']=='start')
    return p.with_suffix(''),a,t,[z for z in a if z.get('sent')]
def meta37(d):
    return {u['stamp']:u for b in (d/'inputs.jsonl').open('rb') if b'"execute"' in b and (u:=json.loads(b)).get('mode_at_query')=='execute'}
q=rd(s/'profiles.json')[target39]
d=report(inc,'done')
h=report(inc,'history')
e=report(inc,'protocol')
x=report(inc,'pool')
assert d['history']==sha(inc/'history.json') and d['storage']==sha(inc/'replay_i2_ids.json')
assert q['incremental_i2']['parent']==e['parent']==d['parent']==sha(tools_dir/q['incremental_i2']['base'])
assert len(h)==100 and all(c['counts']==x['counts']for c in h)
ids=report(inc,'replay_i2_ids')
assert len(set(ids))==len(ids) and set(ids).issubset(set(report(inc,'train_ids')['I2']))
sel={str(ep):{t:{k:p[k]for k in ('n','nll','mae','jaw_mae_mm','jaw_agree')} for t,p in (h[ep-1]['val']if ep else report(inc,'base')).items()} for ep in [0,1,7,15,100]}
audit=dict(metrics=sel,history=d['history'],ifa_nonzero=sum(c['ifa']!=0 for c in h),prior=x['pairs'],counts=x['counts'],kept=len(ids),epochs=len(h),demos=x['demos'],old=e['old_replay'],start=e['start_task'],storage=d['storage'],encoder=e['parent'],code={k:sha(inc/(k+'.py'))for k in ('train','adapt','aligned','pool')},base15=sha(inc/'epoch015.pt'),last=sha(inc/'epoch100.pt'))
def check40(i):
 d,a,t,y=data40(i)
 b=meta37(d)
 frames=[b[s['stamp']] for s in y]
 rates=collections.Counter()
 samples={}
 count=0
 for j,z in enumerate(frames):
  assert abs(z['plan']['state_rows'][-1][6]-z['q'][6])<.001
  for h,k in enumerate(z['plan']['state_rows']):
   if k[6]<1 or k[6]>60:
    samples.setdefault(z['history'][h],[]).append((j,h,round(k[6],2)))
 return [len(b),len(frames),len(samples),list(samples.values())[:7]]

audit['quiet_split']={k:{e:v[e] for e in ['episodes','windows','valid','index_hash']} for k,v in report(training,'audit')['groups'].items()}
audit['registry']={'epoch':q['epoch'],'arm':q['sha256'],'quiet':q['quiet']['sha256'],'entry':Path(q['checkpoint']).name,'place':Path(q['quiet']['path']).name}
audit['live_match']=all(sha(tools_dir/p[k])==p['sha256']for p,k in [(q,'checkpoint'),(q['quiet'],'path'),(q['approach'],'path'),(q['retain_step'],'path')])
mp=cleanmap(s)
audit['unchanged']=mp=={**report(job,'before'),**report(job,'installed')['changed']}
audit['matched_files']=len(mp)
audit['main_logs']=[sha(paths40(i))for i in range(1,16)]
audit['windows']=[check40(i)for i in range(1,13)]
audit['log_counts']=[]
for path in sorted(logs.glob('20261221_19*Quiet2100*.jsonl')):
    a=[json.loads(b)for b in path.open('rb')if b.strip()]
    audit['log_counts'].append([path.name[:15],sum(j['event']=='start'for j in a),sum(bool(j.get('sent'))for j in a)])
audit['checked_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')
print(json.dumps(audit))
