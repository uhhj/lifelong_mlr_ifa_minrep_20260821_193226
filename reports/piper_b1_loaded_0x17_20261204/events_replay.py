"""Apply identical sparse event logic at recorded timestamps, without contacting any device."""
from pathlib import Path
import collections,json,sys
import numpy as np
from binary17 import Binary17
def run(samples):
    shape=Binary17();shape.confirm_open_start(66.)
    events=[]
    for t,mm in samples:
        choice=shape.next_target(float(mm),int(t),trusted=True)
        if choice is not None:
            shape.written(choice,int(t))
            events.append([round((int(t)-int(samples[0][0]))/1e9,3),choice])
    return events
work,out=map(Path,sys.argv[1:])
cache=work/"offline_diagnostics/b1_native_roi_imagenet74_20261203/ode_cache"
meta=json.loads((cache/"metadata.json").read_bytes())
c=np.load(cache/"command.npy",mmap_mode="r");t=np.load(cache/"stamps_ns.npy",mmap_mode="r")
a=[]
for e in meta["episodes"]:
    s,z=e["start"],e["stop"];a.append(run(list(zip(t[s:z],c[s:z,6]))))
f=run(json.loads((out/"field_widths.json").read_bytes()))
g=Binary17();g.confirm_open_start(66.)
assert g.next_target(50,0,trusted=True) is None and g.next_target(49.9,1,trusted=False) is None
assert g.next_target(51,2,trusted=True)==35.;g.written(35.,2)
assert g.next_target(56,3,trusted=True) is None and g.next_target(49,4,trusted=True) is None
assert g.next_target(55,2_100_000_000,trusted=True) is None
assert g.next_target(55.1,2_100_010_000,trusted=True)==66.
(out/"events.json").write_text(json.dumps(dict(demo_event_counts=dict(collections.Counter(map(len,a))),field=f,initial_open=True,
                    minimum_interval_s=2.,thresholds=[50,55],target_mm=[35,66]),indent=2))
