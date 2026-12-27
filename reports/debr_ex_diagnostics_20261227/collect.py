"""Remote read-only verification of completed cohorts, no models loaded. Run from experiment parent."""
import hashlib, json, math, statistics
from pathlib import Path
from datetime import datetime,timezone,timedelta
def js(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(**kw):
    print(json.dumps(kw,allow_nan=False),flush=True)
base=Path('debr_align_1224')
roots=[base,Path('debr_random_align_exec_1226'),Path('debr_ra_align_exec_1226'),Path('debr_kcenter_align_exec_1227')]
reference=js(base/'reference.json')
means=statistics.mean
def idx(r):
    return (r['stage'],r['task'],r['initial_index'])
def agg(rows):
    p={(s,t):sum(5*int(row['success']) for row in rows if idx(row)[:2]==(s,t)) for s in range(6,10) for t in range(6,s+1)}
    return dict(AUC=means(means(p[s,t] for s in range(t,10)) for t in range(6,10)),
                NBT=means(means(p[t,t]-p[s,t] for s in range(t+1,10)) for t in range(6,9)),
                FWT=means(p[t,t] for t in range(6,10)),OldFinal=means(p[9,t] for t in (6,7,8)),
                NewFinal=p[9,9],FinalAll=means(p[9,t]for t in range(6,10)))
def signature(row):
    return [*idx(row),row['initial_sha256'],row['noise_sha256'],row['env_seed']]
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def main():
    expected=[(s,t,i)for s in range(6,10)for t in range(6,s+1)for i in range(20)]
    steps={'OBJECT':105500,'GOAL':76100}
    anchor={}
    for r in roots:
        ex=r!=base
        goal_only=r==roots[-1]
        if not goal_only:
            assert all((r/k).read_text().strip()=='0'for k in ('verification.exit','controller.exit'))
        else:
            assert js(r/'GOAL_PHASE_COMPLETE.json')['episodes']==600
        file=r/('GOAL_REPORT.json'if goal_only else 'REPORT.json')
        report=js(file)
        if ex: assert report['parent_report_sha256']==sha(base/'REPORT.json')
        for key,ref in sorted(reference.items()):
            suite,s=key.split('_')
            if goal_only and suite!='GOAL':continue
            seed=int(s)
            old=sorted(ref,key=idx)
            assert list(map(idx,old))==expected
            for sel in js(r/'protocol.json')['selectors']:
                name=key+'_'+sel
                d=r/'cases'/name
                assert all((d/k).read_text().strip()=='0' for k in ('train_A.exit','evaluate.exit','verify.exit')),name
                cpu=js(d/'FINAL_CPU.json')
                assert cpu['status']=='PASS_CPU_CASE_RECONSTRUCTION' and cpu['episodes']==200 and cpu['seed']==seed and cpu['suite']==suite
                assert cpu['initial_states_and_paired_noise_exact'] and cpu['actual_attempts_all_one']
                assert cpu['contract']==sha(d/'LOCK.json')
                for u,v in {**cpu['light_sha256'],**js(d/'LOCK.json')}.items():
                    assert sha(d/u)==v,(name,u)
                a=js(d/'INPUT.json')
                assert a['variant']=='ALIGN' and a['selector']==sel and a['case']==name
                if ex:
                    assert not cpu['stage6_tensor_deltas_vs_align'] and a['execution_expert']
                    for q in ('input','lock'):
                        assert a['parent_control_'+q+'_sha256']==sha(base/'cases'/name/(q.upper()+'.json'))
                train=js(d/'TRAIN_A.json')
                assert train['objective']=='ALIGN_BC + 0.1*IFA'+(' + 0.1*EXEC_SUP' if ex else '')
                assert train['physical_calls_observed']==dict(production=steps[suite],admission=20)
                assert train['steps']==cpu['production_optimizer']==steps[suite] and cpu['admission_optimizer']==20
                assert train['training_collection_episodes']==0
                epochs=js(d/'EPOCHS_A.json')
                assert [(e['stage'],e['epoch']) for e in epochs]==[(t,i)for t in range(6,10)for i in range(100)]
                assert sum(e['batches'] for e in epochs)==steps[suite]==epochs[-1]['steps']
                assert all(math.isfinite(v) for e in epochs for v in e['totals'].values())
                if ex: assert all((e['totals']['old_eligible']>0)==(e['stage']>6) for e in epochs)
                cps=cpu['checkpoints']
                assert all(cps[str(t)]['strict_load'] and cps[str(t)]['finite'] and cps[str(t)]['sha256']==js(d/('STAGE_A_%d.json'%t))['sha256'] for t in range(6,10))
                rows=sorted(js(d/'OUTCOMES.json'),key=idx)
                assert list(map(idx,rows))==expected
                assert js(d/'EVALUATION_COMPLETE.json')['episodes']==200
                events=[json.loads(l)for l in (d/'EVAL_EVENTS.jsonl').read_text().splitlines()]
                assert len(events)==40
                for i,(u,v) in enumerate(zip(events[::2],events[1::2])):
                    j,t,g=expected[i*10]
                    assert (u['kind'],v['kind'])==('start','complete') and u['run']==v['run']=='A_s%d_t%d_g%d'%(j,t,g//10)
                    assert v['episodes']==10*(i+1) and u['cp_sha256']==cps[str(j)]['sha256']
                for v,o in zip(rows,old):
                    assert type(v['success'])==bool and v['attempt']==1
                    assert v['termination']==('success' if v['success'] else 'timeout600')
                    assert 0<v['steps']<=600 and (v['success'] or v['steps']==600)
                    assert v['cp_sha256']==cps[str(v['stage'])]['sha256']
                    assert signature(v)==signature(o) and v['initial_file_sha256']==o['initial_file_sha256']
                summary=report['by_seed'][suite][s][sel] if ex else report['results'][suite]['by_seed'][s][sel]
                assert summary['cpu_sha256']==sha(d/'FINAL_CPU.json')
                aa=agg(rows)
                assert all(abs(aa[u]-summary['metrics'][u])<1e-8 for u in aa)
                sched=digest([[e[k]for k in ('stage','epoch','batches','sampler_sha256','lr_first','lr_after')]for e in epochs])
                trace=digest([[v['action_stream_sha256'],v['success'],v['steps']] for v in rows[:20]])
                meta=[sched,trace,sha(d/'evaluate.py'),[sha(d/('manifests/task%d.json'%t))for t in range(6,10)],[sha(d/('ifa_task%d.json'%t))for t in range(6,10)]]
                if ex:
                    assert meta==anchor[name],(name,[x==y for x,y in zip(meta,anchor[name])])
                else:anchor[name]=meta
                emit(group=sel+('_EX' if ex else ''),suite=suite,seed=seed,metrics=aa,
                     bits=''.join(str(int(q['success']))for q in rows),pair=digest(list(map(signature,rows))),
                     source=sha(d/'OUTCOMES.json'),cpu=sha(d/'FINAL_CPU.json'),contract=sha(d/'LOCK.json'),
                     checkpoint=cps['9']['sha256'],stage6=trace,schedule=sched,eval_code=meta[2],steps=train['steps'],
                     pretrain=js(d/'INITIAL_A.json')['official_cp_sha256'],report=sha(file))
    emit(finished=datetime.now(timezone(timedelta(hours=8))).isoformat(),cases=33,episodes=6600)
if __name__=='__main__':main()

