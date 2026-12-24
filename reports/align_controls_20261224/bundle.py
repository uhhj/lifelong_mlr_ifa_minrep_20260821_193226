"""Build private transport bundle from accepted frozen inputs. Never publish the bundle."""
from pathlib import Path
import json,hashlib,tarfile,io,random
H=Path(__file__).resolve().parent
S=H.parent/'20261110_s_stripped_mlr_ifa_align'
rec=H.parent/'20261221_recovery_inventory/recovered'
files={}
def put(n,b):
 assert n not in files
 files[n]=b if isinstance(b,bytes) else (b if isinstance(b,str) else json.dumps(b,separators=(',',':'))).encode()
def js(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
for f in (rec/'task_assets').rglob('*'):
 if f.is_file() and f.suffix in ['.bddl','.pruned_init']:put('scene/'+f.relative_to(rec/'task_assets/libero/libero').as_posix(),f.read_bytes())
assert len(files)==16,len(files)
for f in ['prepare.py','queue_run.py','verify.py','smoke.py','protocol.json','launch.sh']:
 put(f,(H/f).read_text(encoding='utf-8-sig'))
cpu=(S/'final_case_cpu.py').read_text()
cpu=cpu.replace("'%s_%s_%d' % (s, v, seed)", "'%s_%d_%s' % (s, seed, v)").replace("for v in ('ALIGN', 'MLR')", "for v in ('Random','RA','KCenter')").replace("'TASK6_S_COMPARISON.json'","'LOCK.json'")
put("final_cpu.py",cpu)
raw=js(S/'FULL_S_BASELINE_OUTCOMES.json')['cases']
assert sum(map(len,raw.values()))==1200
put('reference.json',raw)
for suite in ['GOAL','OBJECT']:
 for seed in [41,42,43]:
  key='%s_%s'%(suite,seed);p='refs/'+key+'/';d=S/'cases'/('%s_ALIGN_%s'%(suite,seed))
  if key=='OBJECT_41':put(p+'ENTRY.json',{'variant':'ALIGN'})
  selection=H.parent/({41:'20261019_ra_coreset_goal_seed41/progress_20261019_222601/ra_evidence',42:'20261018_ra_coreset_goal_seed42/final_evidence',43:'20261019_ra_coreset_goal_extension/progress_20261019_160822/seed43/evidence'}[seed] if suite=='GOAL' else '20261019_ra_object_conditional/completion_20261020/download/evidence/OBJECT_RA_seed%d'%seed)
  import ast
  counts=ast.literal_eval(next(l.split('=',1)[1] for l in (rec/suite/('seed%d'%seed)/'entry/layout.py').read_text().splitlines() if l.startswith('VALID=')))
  src=rec/suite/('seed%d'%seed)/'source'
  if not (src/'caet_v3_exp/bc_labels.py').exists():put(p+'src/caet_v3_exp/bc_labels.py',(rec/'OBJECT/seed42/source/caet_v3_exp/bc_labels.py').read_bytes())
  for f in src.rglob('*'):
   if f.suffix in ['.py','.yaml']:
    b=f.read_bytes()
    if f.relative_to(src).as_posix()=='coreset_exp/model.py':
     s=b.decode();s=s.replace('for t in range(10 if all_datasets else 1):','for t in range(6,10):').replace('initialize_obs_utils=(t==0)','initialize_obs_utils=(t==6)').replace("datasets=[];shape=None","datasets=[None]*6;shape=None").replace("return b,[SequenceVLDataset(","return b,[None if d is None else SequenceVLDataset(")
     b=s.encode()
    put(p+'src/'+f.relative_to(src).as_posix(),b)
  for name in ['resolved_random.json','resolved_eval.json','INPUT.json']:
   put(p+name,js(d/name))
  for name in ['updates.py','admission.py','evaluate.py','case_runtime.py','train.py']:
   put(p+name,(d/name).read_bytes())
  labels=js(H.parent/'20261022_align_object_extension_goal_conditional/gate1_20261022_223846'/(key+'.json'))['tasks']
  selections={}
  for t in range(6,10):
   m=js(d/f'manifests/task{t}.json')['rows']
   a=sorted(m,key=lambda r:(r['task'],r['sample']));random.Random(seed).shuffle(a);assert m==a
   fields=labels[str(t)]['labels_metadata']
   z={r['sample']:r for r in fields}
   assert len(z)==sum(r['bc_valid'] for r in m if r['task']==t)
   for r in m:
    if r['task']!=t:continue
    assert (r['sample'] in z)==r['bc_valid']
    if r['bc_valid']:
     l=z[r['sample']]
     assert l['sample_sha256']==r['sha256'] and r['demo']==l['demo'] and r['u']==l['u'] and l['next_action_index']==r['u']+1
     r['expected_label']=l['next_action_sha256']
   if t<9:
    report=js(selection/'offline_selection'/f'task{t}.json')
    selections[t]={k:report[k] for k in ('selected_ids','original_ids','anchor_ids','random_draw_ids','swap_count')}
    assert set(report['anchor_ids'])<=set(report['selected_ids'])
    assert set(report['anchor_ids'])<=set(report['random_draw_ids'])
   count=sum(x['bc_valid'] for x in m if x['task']==t)+sum(sum(x['bc_valid'] for x in js(d/f'manifests/task{j}.json')['rows'] if x['task']==j and x['sample'] in set(selections[j]['selected_ids'])) for j in range(6,t))
   print(key,t,count,counts[t],flush=True);assert count==counts[t]
   put(p+f'manifest{t}.json',m)
   put(p+f'ifa{t}.json',js(d/f'ifa_task{t}.json'))
  put(p+'selectors.json',selections)
  put(p+'DEBR_VALID.json',counts)
digest={k:sha(b) for k,b in files.items()}
put('frozen.json',digest)
with tarfile.open(H/'.local/code.tgz','w:gz') as z:
 for name,b in files.items():
  ti=tarfile.TarInfo(name);ti.size=len(b);ti.mode=0o600
  z.addfile(ti,io.BytesIO(b))
(H/'code_hashes.json').write_text(json.dumps({'contract':sha(files['frozen.json']),'files':digest},indent=1))
print(len(files),sha(files['frozen.json']),sha((H/'.local/code.tgz').read_bytes()))



