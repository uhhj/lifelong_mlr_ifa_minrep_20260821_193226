"""Check the original safety files and three-frame control, without device access."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
station=Path(sys.argv[1]);sys.path.insert(0,str(station))
from shared_approach import SharedLocator,Target
from b1_placement import B1Placement,CLOSE_MM
from b1_coupled_approach import plan
from b1_height_preview import HeightObserver
from b1_alignment_gate import OVERHEAD_TOLERANCE_MM
from b1_gripper import FRAME_CONFIRM_S
from runner import FRESH_NS,SAFETY_NS

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

before=json.loads(Path(sys.argv[2]).read_bytes())
assert all(sha(station/name)==val for name,val in before.items())
assert OVERHEAD_TOLERANCE_MM==20 and (FRAME_CONFIRM_S,FRESH_NS,SAFETY_NS)==(.025,100_000_000,500_000_000)
stamp=2_000_000_000
p=B1Placement()
xyz=[0.,0.,0.]
def tick(i,ok):
    t=stamp+i*33_333_333
    return p.next_goal(t,True,xyz,55.,vision=dict(stamp=t,aligned=ok))
assert [tick(i,ok) for i,ok in enumerate([True,True,False,True,True,True])]==[None,None,None,None,None,CLOSE_MM]
loc=SharedLocator(np.zeros((3,2)),{})
for full,edge,point in [(False,False,np.zeros(2)),(True,True,np.zeros(2)),(True,False,np.array([20.01,0.]))]:
    tgt=Target(point,full,'control',np.array([1.,0.]),12.,'held',None,edge)
    assert not loc.original_grasp(tgt,None,None,stamp,None,None,None,np.zeros(3),None,None)
assert not plan(wrist_xy=np.zeros(2),overhead_near=True,height=17.,wrist_height=17.,height_ready=True).ready
assert plan(wrist_xy=np.zeros(2),overhead_near=True,height=0.,wrist_height=0.,height_ready=True).ready
report=dict(files=before,grasp_positive_on_third_frame=True,interrupted_streak_reset=True,
            edge_only_blocked=True,partial_xy_blocked=True,over_20mm_blocked=True,height_control_passed=True,
            pika_recheck_ms=25,fresh_ms=100,watchdog_ms=500)
Path('guard_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print('original guard fingerprints and controls passed',len(before))
