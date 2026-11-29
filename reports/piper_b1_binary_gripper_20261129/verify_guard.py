"""Check the offline adapter against the live gate source and archived execution inputs."""
import sys

import numpy as np
import torch

from grip_replay import GateReplay, field_replay, legacy_intent
from train import HERE, GripHead, archived_inputs, read, sha, write


def guard_cases(placement, detector):
    g=GateReplay(placement,detector,True)
    t=0
    close=np.ones(8,dtype=bool)
    open_=np.zeros(8,dtype=bool)
    pos=(100.,100.,-25.)
    out=[]
    def step(n, position, width, aligned, bits):
        nonlocal t
        for _ in range(n):
            t+=33_333_333
            result=g.step(t,t,width,width,position,dict(stamp=t,aligned=aligned),bits)
            if result is not None:
                out.append(result)
    step(8,pos,65.,False,close)
    assert out==[]
    step(3,pos,65.,True,close)
    assert out==[35.]
    step(40,(100.,100.,0.),35.,False,open_)
    assert out==[35.] and g.gate.phase=="carrying"
    step(40, (368.37765,200.77428,0.07947),35.,False,close)
    assert out==[35.] and g.first_gate_release is not None
    step(3, (368.37765,200.77428,0.07947),35.,False,open_)
    assert out==[35.,60.]
    assert g.gate.phase=="released"
    return dict(unaligned_close_blocked=True, early_open_before_dish_blocked=True,
                holds_without_open_intent_even_after_dwell=True, released_only_with_both=True)


@torch.inference_mode()
def run():
    inp=archived_inputs()
    _,station,_=inp.init()
    ident=read(inp.last/"identity_check.json")
    for name in ("runner.py","b1_placement.py","bus.py","ode_wrist_alignment.py"):
        assert sha(inp.live/name)==ident["files"][name]
    old=legacy_intent(inp.live/"runner.py")
    from b1_placement import B1Placement
    head=read(HERE/"training.json")
    saved=torch.load(HERE/"gripper_head.pt",map_location="cpu",weights_only=True)
    assert sha(HERE/"gripper_head.pt")==head["head_sha256"]
    g=GripHead(saved["input_dim"]).eval().cuda()
    g.load_state_dict(saved["head"],strict=True)
    cases=guard_cases(B1Placement,old)
    names=sys.argv[8:]
    result={}
    for name in names:
        result[name]=field_replay(inp,station,g,B1Placement,old,name,ident)
        print(name,int(result[name]["frames"]),flush=True)
    write("guard_proof.json",dict(cases=cases,field=result,cutoff="archived STOP"))
if __name__=="__main__":
    run()
