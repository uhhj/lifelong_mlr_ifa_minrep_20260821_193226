import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tech import audit_episode
if __name__=='__main__':
    root,work=map(Path,sys.argv[1:3])
    ps=[root/r['id'] for r in json.loads((work/'source_identity.json').read_bytes()) if r['outcome']=='success'][::-1]
    with ProcessPoolExecutor(max_workers=6) as pool,(work/'tech.jsonl').open('x') as f:
        for x in pool.map(audit_episode,ps,chunksize=1):print(json.dumps(x,allow_nan=False),file=f,flush=True)
