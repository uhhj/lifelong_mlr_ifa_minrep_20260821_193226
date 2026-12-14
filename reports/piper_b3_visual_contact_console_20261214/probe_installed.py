"""Run the accepted inference probes against the deployed predictor. No CAN/USB clients."""
from pathlib import Path
import sys,hashlib,json
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root))
from build import KEY,sha,save
def read(f):return json.loads(f.read_bytes())
station=Path(sys.argv[1])
receipt=read(out/'installed.json')
prior=read(root/'stage_manifest.json')
assert all(sha(station/n)==h for n,h in prior['candidate'].items())
assert all(sha(out/'backup'/n)==h for n,h in prior['old'].items())
assert all(sha(root/n)==h for n,h in read(root/'complete.json')['code'].items())
assert sha(station/('verified-'+KEY+'.json'))==receipt['report']
import replay,verify
replay.stage_path=verify.stage_path=lambda station: station
replay.ROOT=verify.ROOT=out
# Route the pre-installation comparison to the actual installed fingerprints.
verify.read=lambda p: {'old':receipt['installed']} if p.name=='stage_manifest.json' else read(p)
verify.run(station)
assert read(out/'scheduled.json')==read(root/'scheduled.json')
replay.run(station)
def except_time(v):return [{k:x for k,x in r.items() if k!='ms'}for r in v]
data=read(out/'replay.json')
assert except_time(data)==except_time(read(root/'replay.json'))
import runner
assert Path(runner.__file__).resolve()==(station/'runner.py').resolve()
assert runner.PROFILES[KEY]==read(station/'profiles.json')[KEY]
save(out/'gpu.json',dict(profile=KEY,scheduled=sum(z['count'] for z in read(out/'scheduled.json')),
     archives=len(data),steps=sum(x['n'] for x in data),post_steps=sum(x['post'] for x in data),matches=True,
     clocks_ms=[z['ms'] for z in data],report=receipt['report'],gpu=True))
print('PASS',flush=True)
