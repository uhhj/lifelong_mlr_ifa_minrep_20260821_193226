"""Read-only analysis of archived I2 inputs. No calls to device code."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
CHAIN=ROOT.parent/'i2_e15_chain_20261218'
REC=ROOT.parent/'i2_e15_recovery_20261218'
JAW=ROOT.parent/'i2_e15_jaw_20261217'
COMBO=ROOT.parent/'i2_e15_combo_20261217'
OLD=ROOT.parent/'i2_e15_ternary_20261218'
INC=ROOT.parent/'incremental_i2_original_20261217'
PREV=ROOT.parent/'i2_replay13_20261217'
CACHE=ROOT.parents[2]/'offline_diagnostics/i2_ode_wrist_20261216/cache'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(l)for l in p.read_bytes().splitlines()if l]
def dump(k,x):(ROOT/k).write_text(json.dumps(x,allow_nan=False,ensure_ascii=False,indent=1)+'\n')
def rounded(v):return round(float(v),4)
def dist(x):
    vals=[float(t)for t in x if t is not None and np.isfinite(t)]
    return [len(vals)]+([rounded(t)for t in np.percentile(vals,[0,10,50,90,100])]if vals else [])
def validate():
    assert sha(CHAIN/'chain.pt')=='9429b2e2411e4b32003c999ff0aa2cfd2b08332e14ec7e03d419809b626c1007'
    assert sha(INC/'epoch015.pt')=='e5e12353f5955ed934313591a03f01e77bf7deb15448c155fc868d3c8c5dfd75'
    assert sha(CHAIN/'field_private.npz')=='8bc7c432526bb1b9ae6d142c255d7d2a46ac083622e7c9797a5796f975bed0dc'
    assert sha(CHAIN/'comparison.json')=='4c0ea582e20db592fc45c36aac73be174c1d31f6c80d6996616a40821cc7059c'
    assert sha(COMBO/'phases_private.npz')==read(COMBO/'check.json')['phase_hash']
    for k,h in {"metrics.py":"5f497cf01257e13df7e965be37085b14c70cbf9e679b4dfdebdde9f5afb5e2d9","holdout.py":"0c360fda5b35eb206168134b1bccc86a285a580fcceca6b6d3c6c251db78716b","field.py":"f2281f5c8a268c2802bc5e7e67c43221882d81cd9414dd4e8798732bc505d0f3","train_chain.py":"7553c7b8ae8267958743339be4eac5d1e33fca446e2210bfe01b9bc17eaebb33","chain_utils.py":"bdc1ceeccb07af3fda0c8ce2fd265dbba2ddc718f2bcb0ecdd955ee23159c7bc"}.items():assert sha(CHAIN/k)==h
    assert sha(REC/'recovery.pt')=='9134852d17bd14d84b29c2b5e503bd9dd6e282b52721b276a3a4d69750302fb2'
    assert sha(JAW/'jaw.py')==read(JAW/'verification.json')['sources']['jaw.py']
def get_logs(paths):
    manifest=read(CHAIN/'field_manifest.json')
    assert [sha(p)for p in paths]==[x['sha256'] for x in manifest['rows']]
    meta=read(PREV/'manifest.json')
    hist=read(PREV.parent/'i2_width_delta_20261217/audit.json')
    assert [sha(p.with_suffix('')/'inputs.jsonl')for p in paths]==meta['inputs'][:3]+[x['inputs']for x in hist['logs']]
    z=np.load(CHAIN/'field_private.npz')
    for i,p in enumerate(paths):
        a=[r for r in rows(p)if r.get('sent')]
        hist={r['stamp']:r for r in rows(p.with_suffix('')/'inputs.jsonl')}
        h=[hist[r['stamp']]for r in a]
        assert len(a)==manifest['rows'][i]['n']
        assert np.array_equal(z[f'g{i}'],[r['sent'][6]for r in a])
        assert np.array_equal(z[f'q{i}'],[r['q'][6]for r in a])
        assert all(x['history'][-1]==r['stamp'] and len(x['history'])==8 for r,x in zip(a,h))
        yield i,a,h
def goals(row):
    g=np.full(row['total'],55)
    for j,v in row['changes']:g[j:]=v
    return g
def boundaries(g):return np.flatnonzero(np.diff(g))+1
def binary_end(x,direction):
    return np.flatnonzero(np.diff((x>=50).astype(int))==direction)+1
def first_pair(time,ok):
    v=np.flatnonzero(ok[:-1]&ok[1:]&(np.diff(time)>0))
    return int(v[0])if len(v)else None
def profile(case):
    return {'handle':case[0:3],'block':case[2:5]}
