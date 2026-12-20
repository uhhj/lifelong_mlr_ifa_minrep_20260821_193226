"""One common, predeclared validation rank for equal-budget A23 residuals."""
from common_stage import *
import subprocess
TAGS=['anchor','light','paired']
def sources():
    return {s.name:sha(s)for s in D.glob('*.py')if s.stem in ['common_stage','recode','contact_head','jaw_replay','fit_contact','challenges','tournament','paired_offsets','context_contact','fit_offset','refine_select','anchor_fit','anchor_select']}
def run():
    assert read(D/'anchor_smoke.json')['smoke']['steps']==4
    assert (D/'refit_pick.json').exists()
    assert not (D/'anchor_pick.json').exists()
    plan=dict(tags=TAGS,steps=2430,code=sources(),rule='lowest cost on 8 validation demonstrations and their paired challenges; tie by update then tag order',
       index=sha(D/'index.json'),val=sha(D/'val_probe.json'),train=sha(D/'train_probe.json'),offsets=[sha(D/(sp+'_offset.json'))for sp in ['train','val']],
       experiment='Steady until first predicted drawer CLOSE, Sustain from that observation, A23 close evidence only')
    if (D/'anchor_plan.json').exists():assert plan==read(D/'anchor_plan.json')
    else:save('anchor_plan.json',plan)
    for tag in TAGS:
        print('begin',tag,time.time(),flush=True)
        if not (D/(tag+'_done.json')).exists():
            subprocess.run([sys.executable,'-B','-u','anchor_fit.py',tag],check=True,cwd=D)
    assert sources()==plan['code']
    choices=[]
    for tag in TAGS:
        meta=read(D/(tag+'_done.json'))
        assert meta['updates']==2430 and meta['sha']==sha(D/(tag+'_best.pt'))
        assert meta['config']['batch']==256
        hist=read(D/(tag+'_history.json'))
        assert len(hist)==30 and min(hist,key=lambda r:r['cost'])==meta['best']
        choices.append(dict(tag=tag,step=meta['best']['steps'],epoch=meta['best']['epoch'],
            cost=meta['best']['cost'],sha=meta['sha'],updates=meta['updates']))
    pick=min(choices,key=lambda r:(r['cost'],r['step'],TAGS.index(r['tag'])))
    save('anchor_pick.json',dict(pick=pick,choices=choices,plan=sha(D/'anchor_plan.json'),time=time.time()))
    print('PASS',pick,flush=True)
if __name__=='__main__':run()
