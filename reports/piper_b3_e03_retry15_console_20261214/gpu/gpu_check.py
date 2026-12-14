from pathlib import Path
import sys
from stage import KEY,read,sha,save
import verify
out=Path(__file__).resolve().parent
station=Path(sys.argv[1])
m=read(out/'audit.json')
assert sha(out/'verify.py')==m['scripts']['verify.py']
assert sha(station/'runner.py')==m['installed']['installed']['runner.py']
assert read(station/'profiles.json')[KEY]['residual_sha256']==m['installed']['package']['candidate.npz']
# Reuse the archived verifier, redirect only its two report destinations.
reports=[]
verify.save=lambda path,data:reports.append(data)
verify.run(station)
assert len(reports)==2 and reports[0]==reports[1]
save(out/'gpu_verified.json',reports[0])