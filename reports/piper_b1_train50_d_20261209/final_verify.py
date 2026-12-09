"""Read the completed run and verify actual optimizer-batch counts and resource identity."""
from collections import Counter
from datetime import datetime,timezone,timedelta
import hashlib,json
from pathlib import Path
import sys

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()

def verify(recordings,run):
    project=recordings.parents[1]
    audit=project/'diagnostics/b1_train_audit_20261209'
    cache=run/'cache'
    baseline=read(run/'original_inputs.json')
    for v in read(audit/'source_identity.json'):
        for fname,key in [('alignment.jsonl','alignment_sha256'),('episode_summary.json','summary_sha256')]:
            assert digest(recordings/v['id']/fname)==v[key]
    for fname,value in baseline['audit'].items():assert digest(audit/'results'/fname)==value
    for rel,v in baseline['existing_model_stats'].items():
        st=(project/rel).stat()
        assert (st.st_size,st.st_mtime_ns,st.st_ino)==(v['size'],v['mtime_ns'],v['inode'])
    station=read(run/'prior_station_hashes.json')
    for rel,h in station.items():assert digest(project/rel)==h
    for key,h in read(cache/'preflight.json')['hashes'].items():assert digest(cache/key)==h
    pre=read(run/'preflight.json');hist=read(run/'D/history.json')
    status=read(run/'D/status.json')
    assert status['stage']=='complete' and status['epoch']==len(hist)==50 and status['steps']==16050
    for name,h in status['sha'].items():assert digest(run/'D'/name)==h
    sel=read(cache/'selection.json')['splits']['train'];types={r['id']:r['group'] for r in sel}
    records=[]
    for i,e in enumerate(hist,1):
        file=run/'D/sampling'/f'epoch_{i:03}.json'
        assert e['sampling_sha256']==digest(file)
        sample=read(file)
        batches=sample['per_optimizer_batch']
        assert len(batches)==321 and all(sum(x)==32 for x in batches[:-1]) and sum(batches[-1])==3
        counts=[sum(x[j] for x in batches) for j in range(3)]
        assert counts==sample['counts']==e['sample_counts']==pre['epoch_plan'][i-1]['count']
        by_group=Counter()
        assert set(sample['by_episode'])==set(types)
        for episode,n in sample['by_episode'].items():by_group[types[episode]]+=n
        assert [by_group[g] for g in sample['category_order']]==counts
        records.append(dict(epoch=i,counts=counts,batch_file_sha256=e['sampling_sha256']))
    lock=read(run/'evaluation/selection.json')
    val=read(run/'evaluation/validation_scores.json')
    best=min(val,key=lambda r:tuple(r[k] for k in lock['rule']))
    assert [r['epoch'] for r in val]==list(range(5,51,5))
    assert lock['weight']==best['weight']==status['sha'][f"ema_{best['epoch']:03}.pt"]
    test=read(run/'evaluation/test_results.json')
    assert test['locked']==lock and test['split']=='test' and len(test['outcomes'])==8
    for r in test['outcomes']:
        for n in ['1','3']:
            for phase,timing in r['timing'][n]['phases'].items():
                if timing['status']=='timed':
                    assert timing['predicted_row']-timing['expert_row']==timing['offset_frames']
                    assert timing['abs_within_eight']==(abs(timing['offset_frames'])<=8)
    result=dict(finished_verification=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                updates=status['steps'],selected_epoch=best['epoch'],selected_sha256=best['weight'],
                unchanged_source_episodes=len(read(audit/'source_identity.json')),
                preserved_station_models=len(station)-1,preserved_prior_experiment_files=len(baseline['existing_model_stats']),
                cache_files_verified=len(read(cache/'preflight.json')['hashes']),checkpoint_sha256=status['sha'],epochs=records,
                selected_relative_path='D/ema_%03d.pt'%best['epoch'])
    tmp=run/'final_audit.tmp'
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n',encoding='utf8');tmp.replace(run/'final_audit.json')
    print(json.dumps(dict(steps=result['updates'],selected_epoch=result['selected_epoch'],epochs=len(records))),flush=True)

if __name__=='__main__':verify(*map(Path,sys.argv[1:3]))
