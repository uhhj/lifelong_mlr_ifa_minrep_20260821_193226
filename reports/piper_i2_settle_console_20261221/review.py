"""Offline verification of metadata, code and rebuilt goal streams. Standard library only."""
from pathlib import Path
import ast,hashlib,json,math,struct
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):return json.loads((D/(k+'.json')).read_bytes())
def main():
    a,b,e,d,p=map(read,('replay','validation','evidence','dispatch','precision'))
    assert __debug__ and e['selected']==e['id']==a['profile']==b['profile']==d['profile']==p['serial']['profile']
    assert e['transport']=='pika_usb17' and e['duration']==a['duration']==b['duration']==30
    assert e['mm']==[5,30,55] and e['step']==1560 and e['approach']['step']==1440
    assert e['jaw_epoch']==13 and e['retain']['epoch']==15 and e['family']=='MLR+IFA'
    assert e['manifest']==e['oracle']['candidate']==a['manifest']
    assert e['model']==a['sha256'] and e['a23']==a['step_file_sha']
    for key,other in [('transition','transition'),('held','held'),('retain','residual'),('approach','approach')]:
        assert e[key]==a[other] and len(e[key]['sha256'])==64
    for k,h in e['code'].items():
        assert Path(k).name==k and k.endswith('.py') and sha(D/k)==h,k
        ast.parse((D/k).read_text(encoding='utf-8'))
    assert e['changes']['old_count']==46 and e['changes']['count']==47 and e['old_profiles_intact']
    assert e['before_files']==201 and e['after_files']==203 and e['changes']['unchanged']==199
    assert e['new_profile_fields']==['arm_adapter','settle_held','settle_transition','version']
    changed=e['changes']['changed']
    assert set(changed)=={'runner.py','profiles.json','verified-'+e['id']+'.json','settle_predictor.py'}
    assert e['changes']['source']==e['code']['install.py'] and changed['settle_predictor.py']==e['code']['settle_predictor.py']
    for x,k in [(a,'validate'),(b,'native_val'),(d,'dispatch')]:
        assert x['source']==e['code'][k+'.py'] and x['hardware_commands']==0
        assert x['runner']==changed['runner.py'] and x['adapter']==changed['settle_predictor.py']
    assert a['registry']==b['registry']==changed['profiles.json']
    assert a['pipeline']==b['pipeline']==dict(cameras=2,frames=8,short_histories=7,message_goal=55)
    assert a['native_can_offline_verified'] and a['execution']==b['execution']=='mock'
    assert a['dispatch_mm']==b['dispatch_mm']==[55,5,55,30,55]
    assert a['decoded_mm']==b['decoded_mm'] and all(abs(x-y)<.021 for x,y in zip(a['decoded_mm'],a['dispatch_mm']))
    assert a['n']==1958 and a['reset_checks']==10 and len(d['rows'])==len(a['windows'])==5
    assert [t['n']for t in a['windows']]==[455,210,320,269,704]
    assert sum(t['identical_approach']for t in a['windows'])==656
    for row,m in zip(a['windows'],d['rows']):
        assert row['n']==m['windows'] and m['same_as_projection']
        assert not row['goal_differences'] and not row['phase_differences']
        assert row['max_error_rad']<6.e-9 and row['max_logit_error']<.000002
        assert row['changes']==[list(k)for k in zip([0]+m['indices'],m['goals'])]
        assert row['first_handoff']==m['indices'][:1]==[row['identical_approach']]
        v=[]
        for at,goal in row['changes']:
            assert goal in (5,30,55) and 0<=at<row['n']
            if v:v.extend([v[-1]]*(at-len(v)))
            assert len(v)==at
            v.append(goal)
        v.extend([v[-1]]*(row['n']-len(v)))
        assert [v.count(mm) for mm in e['mm']]==row['counts']
        assert hashlib.sha256(struct.pack('<'+'q'*len(v),*v)).hexdigest()==m['target_hash']==row['targets']
    assert [z['indices']for z in d['rows']]==[[145,166],[139,152],[121,144],[124,138],[127,212,365,478,530]]
    assert b['n']==e['oracle']['n']==sum(z['n']for z in b['windows'])==3408
    assert len(b['windows'])==8 and [t['counts']for t in b['windows']]==e['oracle']['episode_counts']
    assert b['targets']==e['oracle']['goals'] and b['phase_hash']==e['oracle']['stage']
    r,c=p['serial'],p['batched']
    assert r['source']==e['code']['serial_precision.py']and c['source']==e['code']['paired_precision.py']
    assert not b['original_cache_pass'] and c['cached']['max_rad']==b['max_error_rad']
    assert round(math.degrees(b['max_error_rad']),3)==.504 and c['cached']['over_01deg']==1
    assert c['cached']['worst']==r['index']==2774 and r['sustain_weight']==1
    assert c['largest'][0]['index_axis']==2 and c['largest'][0]['position']==166
    assert r['modes']['single']['index']==r['modes']['active_component']==2 and r['modes']['teacher']['index']==1
    assert r['teacher']==[0.,0.] and r['movement']['max_rad']==r['logit_peak']==r['mix_peak']==0.
    assert r['phases']==r['widths']==r['commands']==0 and r['n']==3408
    assert r['features']==r['proposal']==0 and c['visual_rows']==0
    live=e['preview']
    assert e['window_visible'] and not e['physical_execution'] and live['mode']=='preview'
    assert live['selected'] and live['manual_preserved'] and live['usb_online']
    assert live['events']=={'preview':1} and live['button']=='disabled'
    assert not live['execution_started']and not live['hardware_commands']
    assert live['can_rx_delta']==live['can_tx_delta']==live['full_predictions']==0
    assert not e['passive']['pairs'] and not e['passive']['status']and e['passive']['tx_delta']==0
    assert e['motor']['n']==3333 and e['motor']['zero']==0
    for cam in live['cameras'].values():
        assert cam['n']==300 and cam['frame_gap']==cam['device_gap']==0
    print('PASS 47 entries | 46 preserved | Pika 0x17 5/30/55 mm | 30 s')
    print('PASS 1958 archive windows | 656 unchanged approach | 3408 matched serial windows')
    print('Batch comparison differs at a near-tied mode. Original comparison retained.')
    print('PARTIAL live preview | dual video and USB online | no CAN feedback | no commands')
if __name__=='__main__':main()
