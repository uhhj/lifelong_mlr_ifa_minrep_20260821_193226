"""Additional paired checks for the audited bridge. Frozen selection preserved."""
from fixed_eval import *
from distinct import Revised
def revised():
    meta=read(D/'revision.json')
    assert meta['prior']==sha(D/'selection.json') and meta['extra']==sha(D/'distinct.pt')
    selected()
    return Revised().eval()
def run():
    seed(218);m=revised()
    out=[];check=[]
    for i in range(5):
        b=field(i);item=one(i,b,m,'r_')
        out.append(item);save('r_fixed.json',out)
        first=decisions(i);new=decisions(i,'r_')
        delta=pos(arr(first['directions']['contact']))-pos(arr(new['directions']['contact']))
        x=first['model']['code'];y=new['model']['code']
        z=dict(i=i,jaw_diff=int((x!=y).sum()),raw_delta=np.max(np.linalg.norm(delta,axis=1)),
                after_cube=int((x==1).sum()))
        check.append(z);log(z)
    save('repair_comparison.json',check);audit()
    log('PASS')
if __name__=='__main__':run()
