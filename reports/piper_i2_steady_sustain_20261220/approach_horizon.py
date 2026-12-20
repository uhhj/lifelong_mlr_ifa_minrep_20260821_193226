"""Longer replay of archived approaches, not success forecasts.
Paired starts with real disturbances; anchored uses command-response differences alone.
"""
from recursive import *
@torch.inference_mode()
def run():
    seed();audit()
    w=response();m=Experts();head=final()
    raw=load(D/'final_fixed_private.pt')
    rows=[]
    for i,start,end in [(0,90,106),(1,106,127),(0,106,116)]:
        for H in ([6,end-start]if end-start>6 else [end-start]):
            b=Trial(i,dict(near=[start,end]),H)
            for mode in ['paired','anchored']:
                report={}
                for name in ARMS:
                    out=roll(b,name,m,head,w,raw,mode)
                    ok=out['ok']
                    p0=pos(b.m[b.ix])
                    z=out['path'][:,-1]
                    row=merge(out,ok)
                    row.update(start=p0[0].round(4),end=(p0[0]+z[0]).round(4),steps=H,
                       first=changes(out['code'][0]),invalid=int((~ok).sum()),
                       valid_first=bool(ok[0]),limits=[out['path'][0].min(0).round(4),out['path'][0].max(0).round(4)])
                    report[name]=row
                print(i,start,H,mode,[(n,report[n]['end'],report[n]['first'])for n in ['sustain','refined']],flush=True)
                rows.append(dict(i=i,start=start,h=H,mode=mode,n=len(b.ix),models=report))
    save('horizon.json',rows)
    print('PASS')
if __name__=='__main__':run()
