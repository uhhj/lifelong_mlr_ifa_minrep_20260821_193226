from pathlib import Path
import sys,json
import numpy as np
from batch_quality import passive_window
from check_can import check, RECORD
from check_held_events import inspect

def main(root,work):
    chosen=[v for v in json.loads((work/'source_identity.json').read_bytes()) if v['outcome']=='success']
    files=sorted((root.parents[1]/'diagnostics/piper_passive_autoreconnect').glob('frames-*.bin'))
    spans=[]
    for f in files:
        n=f.stat().st_size//RECORD.itemsize
        if n:
            raw=np.memmap(f,mode='r',dtype=RECORD,shape=(n,))
            spans.append((f,int(raw[0]['mono']),int(raw[-1]['mono'])))
    with (work/'bus.jsonl').open('x') as out:
        for item in chosen[::-1]:
            p=root/item['id'];r=[json.loads(x) for x in (p/'alignment.jsonl').read_bytes().splitlines()]
            t0=r[0]['sample_monotonic_ns'];t1=r[-1]['sample_monotonic_ns']
            seg=[f for f,a,b in spans if a<=t1+1_000_000_000 and b>=t0-1_000_000_000]
            q={'id':p.name}
            try:
                matching,passive=passive_window(seg,t0,t1)
                q['passive']=passive
                if matching:
                    q['independent']=check(p,matching)
                    q['held']=inspect(root.parent,p.name,seg)
                else:q['error']='no overlapping archive'
            except Exception as e:q['error']=str(e)
            print(json.dumps(q,allow_nan=False),file=out,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
