"""Recreate the original input checks from public metadata inside a fresh private experiment directory.
The scripts live one folder below offline_training. The matching source data remain private.
"""
from common_stage import *
from datetime import datetime,timezone
RECORDS=[["20261220_211928","032dd746f17548f62c72cc965d6b36dc565c928b241b3334e4acdc351267ea34","e488b74438fee091717e967220eff533477ce7d2645f1dd3e6247ec1ef4dbd2d",201],["20261220_212020","524e83178bf9d7725a4211c139ee24a596eba9c7c886f4836b44ab889d8360a6","02bde8cef404cff2d67dfa03ac83e9d5b1a4dd82ed6cb4d1189ab42257fd41c3",128],["20261220_150317","884f7dd15e6f9e2a789c3af1f4ae85193c853596d6be03cc91e099080fc0a921","693377500515b8500dc9246a38649fee86f697c4b336cdabe410899e290b1dd9",261],["20261220_150417","91fa7c3f0b7b20f5b2eb8ceac0a0ccce9986b8a78d05d7d055c6e6330aafacfa","112b61053b10cd26238d3a09d1c0a74f403e48affc81d5587f6906aee9cdd216",214],["20261220_150631","12c0698faa8936d82c4e780bc1e8c7053e3cfcca82e8ddadbc36646f7d5c76a1","99d816180133a25b1d5716308590ac5240b1adb06fdd8cc00003054e71079e57",172],["20261220_150738","3efd0e60c8d559e5a667f9f1f6bf9892879b3d336451018678f9ebc040744b6e","40442ba4fbd108de4b1c177c6c6f37f4e64b2f1d9cb228b18f9b230e09057c71",278],["20261220_150902","7de73f987d4501ab04a925b10ff9b2ef35d69719e26348182746270215252608","88cf01608759a882e6d01cbde1e06824fc5a50129c00bf4cc0eb714d2057774d",203],["20261217_205040","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3","c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89",704]]
def run():
    assert not (D/'lock.json').exists()
    snap={str(q.relative_to(S)):sha(q)for q in S.rglob('*') if q.is_file() and q.suffix in ('.py','.json')and '__pycache__'not in q.parts}
    assert len(snap)==199 and hashlib.sha256(json.dumps(snap,sort_keys=True).encode()).hexdigest()=='200a442a5a654baa56a3d163d0f54d12e118a3c30fcc895cb0c624694a299fe9'
    parents={p.name:sha(p) for p in [STEADY,SUSTAIN,A23]}
    assert parents=={"steady_offline.pt":"cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4","sustain_offline.pt":"5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74","step_A23.pt":"051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436"}
    for stamp,h,h1,n in RECORDS:
        p,=(WD/'policy_runs').glob(stamp+'_*I2-*.jsonl')
        assert sha(p)==h and sha(p.with_suffix('')/'inputs.jsonl')==h1
        assert sum(bool(json.loads(x).get('sent'))for x in p.open('rb')if x.strip())==n
    save('lock.json',dict(station=snap,parents=parents,records=RECORDS,ts=datetime.now(timezone.utc).isoformat()))
    assert audit()['station']==199
if __name__=='__main__':run()
