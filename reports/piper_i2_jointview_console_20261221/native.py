"""Verify the installed artifact with the station's production thread count and JIT settings."""
from validate import *
def verify():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    assert action=='installed' and cfg==check_base(s) and check_entry(s)==48
    before=all_hash(s)
    assert before=={**read(ROOT/'before.json'),**read(ROOT/'installed.json')['changed']}
    assert read(s/PROOF)==read(ROOT/'stage_preview.json')
    model=runner.load_policy(cfg)
    assert type(model)==jointview_predictor.JointView
    pipeline=transport(model,Recorded(0).payload(0))
    assert pipeline==read(s/PROOF)['pipeline']
    goals=dispatch_test(cfg,None)
    decoded=packet_test(s)
    assert goals==ref['goals'] and decoded==ref['packet']
    print('loaded and checked production pipeline',flush=True)
    timing=[]
    with torch.inference_mode():
        result=replay(model,timing)
    assert len(timing)==704 and len(result['windows'])==1
    row=result['windows'][0]
    prior=read(s/PROOF)['windows'][5]
    for k in ['axes','targets','changes','images','phases','stage4','parent_exact']:assert row[k]==prior[k],k
    assert before==all_hash(s)
    record(ROOT/'installed_preview.json',dict(profile=ID,source=digest(Path(__file__)),proof=digest(s/PROOF),
        dispatch_mm=goals,decoded_mm=decoded,peak_mib=torch.cuda.max_memory_reserved()//1048576,
        pipeline=pipeline,hardware_commands=0,threads=4,jit='default',**result))
    print('PASS production',row['n'],row['latency_ms'],flush=True)
if __name__=='__main__':verify()
