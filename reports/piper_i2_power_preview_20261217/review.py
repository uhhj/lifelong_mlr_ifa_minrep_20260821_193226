from pathlib import Path
import json
rows=json.loads(Path(__file__).with_name("samples.json").read_bytes())
assert len(rows)==2
for r in rows:
    assert r["n"]==r["full"]==r["continuous"]==r["modes"]["preview"]==300
    assert not (r['missing'] or r['writes'] or r['commands'] or any(r['counters'][1:]))
    assert r['can']['0x2a1'][1]=='0000000000000000'
    assert all(r['can'][k][0]>0 for k in ('0x2a5','0x2a6','0x2a7'))
    assert r['q'][1]<-1 and r['grip']=={'55.0':300} and r['stage']=={'J35':300}
    print(r['local'], r['hz'],r['delay_ms'],r['max_deg'])
