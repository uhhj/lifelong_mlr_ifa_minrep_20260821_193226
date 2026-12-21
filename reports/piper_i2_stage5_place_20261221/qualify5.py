"""Frozen stability profile before place-head fitting."""
from jitter5 import *
from unity5 import test
def main():
    init();state()
    candidate=get('unity')['selected']
    w=candidate['weights']
    assert abs(sum(w[1])-1)<.00001
    rows=[compare(i,{'unit':w})for i in range(3)]
    if not all('bands' in r['unit'] for r in rows):
        out('unity_raw',rows);return
    ref=test(np.array(w),list(runs('test')))
    out('stability',dict(weights=w,val=candidate,heldout=ref,records=rows))
    emit('TEST',ref)
if __name__=='__main__':main()
