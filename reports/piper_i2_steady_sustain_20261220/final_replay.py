"""Locked field regression. Check independent replay and an open-aperture counterfactual."""
from staged_replay import run as evaluate,archive
from candidate import *
from recode import Trunk
@torch.no_grad()
def sensitivity():
    r=ContextReplay();m=final()
    tr=Trunk()
    fixed=read(D/'final_fixed.json')['replay']
    rows=[]
    for i,old in enumerate(fixed):
        b=archive(i);end=old['actual']['first_close']
        if end is None:end=old['n']-1
        stop=min(old['n'],end+40)if i!=0 else old['n']
        vals={}
        for gap in [None,53.,54.,55.,56.,57.]:
            f=replace_stream(b,end,stop,tr,gap)
            z=pathway(r,m,f)
            idx=np.flatnonzero(z['w']==5)
            hit=int(idx[0])if len(idx)else None
            if gap is None:
                assert hit==(old['new']['first_close'] if (old['new']['first_close']or 0)<stop else None)
            vals[str(gap)]=dict(first=hit,maximum=float(z['margin'].max()),maximum_at=int(z['margin'].argmax()))
        print(i,[v['first']for v in vals.values()],flush=True)
        rows.append(dict(end=end,stop=stop,values=vals))
    save('final_aperture.json',rows)
if __name__=='__main__':
    evaluate('final_',final,ContextReplay,pathway,'final_pick.json')
    sensitivity()
    print('PASS APERTURE')
