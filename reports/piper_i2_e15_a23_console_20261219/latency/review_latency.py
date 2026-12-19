"""Local, dependency-free check of the deployment and playback summaries."""
from pathlib import Path
import hashlib, json, math
D=Path(__file__).resolve().parent
PRE=D.parent if (D.parent/'deployment.json').is_file() else D.parent/'e15_console'


def data(k):
    return json.loads((D/k).read_bytes())


def sha(k):
    return hashlib.sha256((D/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def ordered(x):
    return len(x)==5 and sorted(x)==x and all(math.isfinite(v) and v>0 for v in x)


def audit():
    assert __debug__
    initial=json.loads((PRE/'deployment.json').read_bytes())
    timeline=json.loads((PRE/'site_timeline.json').read_bytes())
    a=data('stage.json')
    x=data('release.json')
    full=data('comparison.json')
    pair=data('paired.json')
    play=data('clock.json')
    wait=data('confirm_delay.json')
    assert x['state']=='installed' and x['changed']==['ready_predictor.py']
    assert not x['hardware_commands'] and not x['live_preview']
    assert x['profile']==a['profile']==initial['profile']==wait['profile']
    assert x['before']==x['backup']==a['previous']==initial['registry']['hashes']['ready_predictor.py']
    assert x['after']==a['new']==sha('ready_predictor.py') and x['before']!=x['after']
    assert x['registry_count']==initial['registry']['count']==43
    assert x['unchanged']==a['unchanged']==146
    assert a['runner']==x['runner']==initial['registry']['hashes']['runner.py']
    assert a['profiles']==x['profiles']==initial['registry']['hashes']['profiles.json']
    assert a['desktop']==x['desktop']==initial['registry']['desktop']
    assert data('stage_panel.json')==initial['selection'] and x['panel_matches']
    for k,h in x['evidence'].items():
        assert sha(k)==h,k
    sources=[(a,'stage_latency.py'),(wait,'confirm_delay.py'),(full,'compare_windows.py'),
             (pair,'compare_preview.py'),(play,'stream_check.py')]
    for doc,file in sources:
        assert doc['source']==sha(file)
    for f in D.glob('*.py'):
        compile(f.read_text(encoding='utf-8'),f.name,'exec')
    assert pair['raw']==play['site']==wait['site']==timeline['log']
    assert pair['inputs']==wait['inputs']==timeline['inputs']
    assert play['cameras']==wait['cameras'] and wait['hardware_commands']==0
    assert len(wait['attempts_ms'])==3
    for w,r in zip(wait['attempts_ms'],timeline['attempts']):
        assert w['previous_frame']<0<w['selected']<w['previous_prediction']<w['next_prediction']
        assert w['selected']==max(w['possible_full_endpoints'])==r['first_image_ms']
        assert min(w['possible_full_endpoints'])<w['selected']
        assert w['next_receipt']==r['arrival_ms']
        assert abs(w['previous_prediction']+w['between_predictions']-w['next_prediction'])<.0002
    for b in (pair,full,play):
        assert b['new']==x['after'] and b['old']==x['before'] and b['profile']==x['profile']
        assert b['hardware_commands']==0 and b['quantiles']==[0,50,95,99,100]
    batches=data('batch_comparison.json')
    assert batches['hardware_commands']==0 and batches['quantiles']==[0,50,95,99,100]
    for label,code in [('standard','batchcheck.py'),('prepacked','castcheck.py')]:
        assert batches[label]['source']==sha(code)
        assert all(ordered(row['quantiles_ms']) for row in batches[label]['entries'])
    assert [(v['batch'],v['unequal_images']) for v in batches['standard']['entries']
            if v['unequal_images']]==[(6,120)]
    assert all(v['windows']==49 and v['max_abs']==0 for v in batches['prepacked']['entries'])
    assert {v['batch'] for v in batches['prepacked']['entries']}=={2,4,8,16}
    assert full['parent']==initial['files']['preview_a23.py']
    assert full['all_predictions_and_traces_identical']
    assert full['mock_targets']==initial['installed']['mock_targets']
    assert full['decoded_mm']==initial['installed']['decoded_mm']
    assert full['pipeline']==initial['installed']['pipeline']
    for k,start,n in [('validation','staged',3408),('historical','installed',3913)]:
        z=full[k]
        assert z['count']==n==sum(z['batches'].values())
        assert z['windows']==initial[start]['windows'] and z['changed']==[0,0,0,0]
        assert ordered(z['old_ms']) and ordered(z['new_ms'])
        print(k,n,z['changed'],'P50 ms',z['old_ms'][1],z['new_ms'][1])
    assert full['historical']['totals']==initial['installed']['totals']
    assert full['validation']['targets']==initial['staged']['targets']
    assert pair['windows']==193==sum(pair['batches'].values()) and pair['partial']==3
    assert pair['max_error']==0 and not pair['changes']
    assert len(pair['edges'])==15 and dict(pair['edges'])['same_id_new_pixels']==1
    assert ordered(pair['base_ms']) and ordered(pair['cached_ms'])
    assert len(pair['trials'])==3
    installed=data('installed_preview.json')
    for k in ('profile','old','new','windows','partial','edges','raw','inputs','source','batches',
              'hardware_commands','changes','max_error'):
        assert installed[k]==pair[k],k
    assert ordered(installed['base_ms']) and ordered(installed['cached_ms'])
    print('Installed full-window check',installed['windows'],installed['max_error'])
    print('Preview',pair['windows'],'P50/P95 ms',pair['base_ms'][1:3],pair['cached_ms'][1:3])
    assert play['timing_only'] and len(play['runs'])==6 and play['deadline_ms']==150
    check=play['original_check_allowance_ms']
    last=timeline['attempts'][-1]
    assert abs(last['reject_ms']-last['arrival_ms']-check)<.0002
    for run in play['runs']:
        assert run['windows']==sum(run['goals'])
        assert len(run['trials'])==3 and ordered(run['click_grid_ms'])
        assert 0<=run['estimated_in_time']<=run['grid_n']
        assert run['estimated_original_clicks']==sum(q[-1]<150 for q in run['trials'])
        for w,z,arrival,estimate in run['trials']:
            assert abs(w+z-arrival)<.00021 and abs(estimate-arrival-check)<.00021
    for d in [0,20]:
        for p in ['old','new']:
            matching=[r for r in play['runs'] if r['added_ms']==d and r['policy']==p]
            assert len(matching)==(2 if d==0 else 1)
            vals=[q[-1] for r in matching for q in r['trials']]
            print('Timing only',d,p,sum(t<150 for t in vals),'of',len(vals),'max',max(vals))
    print('PASS. Original 150 ms path retained. No hardware command in these checks.')


if __name__=='__main__':
    audit()
