"""Replay the same validation and field windows through both predictors with in-memory actuation."""
from stage_latency import *
import collections, importlib.util, time, hashlib, json
import numpy as np, torch, cv2

v = Path(sys.argv[1]).resolve()
baseline = Path(sys.argv[2]).resolve()
paths = list(map(Path,sys.argv[3:]))
sys.argv = [sys.argv[0], str(v), 'stage']
import preview_a23 as original
loadcase = original.loadcase


def historical(file):
    samples,load = loadcase(file)
    raw = file.with_suffix('')/'inputs.jsonl'
    records = [json.loads(z) for z in raw.read_bytes().splitlines() if z]
    actual = {z['stamp']:[tuple(a['cameras'][name]['sequence'] for name in ('external','wrist'))
                           for a in z['window']] for z in records}
    def get(i,session):
        pix,req,ts,_ = load(i,session)
        return pix,req,ts,actual[ts[-1]]
    return samples,get


def baseline_model():
    spec=importlib.util.spec_from_file_location('original_ready',baseline/NAME)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.I2Ready(original.cfg)


class Comparing:
    def __init__(self,old,new):
        self.old=old
        self.new=new
        self.start()

    def start(self):
        self.timings=[[],[]]
        self.changed=torch.zeros(4,device='cuda')
        self.batches=collections.Counter()
        self.reset_history()

    def reset_history(self):
        self.old.reset_history()
        self.new.reset_history()
        assert not self.new.core.previous_frames

    @torch.inference_mode()
    def predict_window(self,*args):
        results=[None,None]
        for k in ((0,1) if len(self.timings[0])%2==0 else (1,0)):
            x=(self.old,self.new)[k]
            before=time.perf_counter_ns()
            results[k]=x.predict_window(*args)
            self.timings[k].append((time.perf_counter_ns()-before)/1.e6)
        self.trace=self.new.trace
        d=[k for k in self.trace if self.trace[k]!=self.old.trace[k]]
        assert results[0]==results[1] and self.trace==self.old.trace,(len(self.timings[0]),d)
        for i,(a,b) in enumerate(((self.old.core.visual,self.new.core.visual),
                                  (self.old.core.latent,self.new.core.latent),
                                  (self.old.core.values,self.new.core.values),
                                  (self.old.memory,self.new.memory))):
            self.changed[i]+=torch.any(a!=b).float()
        self.batches[next(n for n,g in self.new.core.graphs.items() if g==self.new.core.graph)]+=1
        return results[1]

    def summary(self):
        diffs=[int(x) for x in self.changed.cpu().tolist()]
        assert diffs==[0]*4,diffs
        pct=lambda x: np.percentile(x,[0,50,95,99,100]).round(4).tolist()
        return dict(count=len(self.timings[0]),changed=diffs,old_ms=pct(self.timings[0]),
                    new_ms=pct(self.timings[1]),batches=dict(self.batches))


def check():
    assert __debug__ and len(paths)==8 and baseline!=v
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    src=read(D/'stage.json')
    assert digest(v/NAME)==src['new'] and digest(baseline/NAME)==src['previous']
    assert all_hash(baseline)==expected() and all_hash(v)=={**expected(),NAME:src['new']}
    assert original.cfg==check_base(v)
    old=baseline_model()
    print('old loaded',flush=True)
    new=original.runner.load_policy(original.cfg)
    assert type(new)==original.ready_predictor.I2Ready and new.name=='A23'
    print('candidate loaded',flush=True)
    original.loadcase=historical
    example=historical(paths[3])[1](0,0)
    pipeline=original.transport(new,example)
    packets=original.packet_test(v)
    goals=original.dispatch_test(original.cfg,None)
    assert packets==original.ref['packet'] and goals==original.ref['goals']
    print('PASS transport, frame and USB mocks',flush=True)
    m=Comparing(old,new)
    stats=original.validation(m,[])
    val=dict(**stats,**m.summary())
    print('PASS validation',val['count'],val['changed'],flush=True)
    m.start()
    stats=original.archives(m,paths,[])
    field=dict(**stats,**m.summary())
    assert val['count']==3408 and field['count']==3913
    assert all_hash(baseline)==expected() and all_hash(v)=={**expected(),NAME:src['new']}
    report=dict(profile=ID,new=src['new'],old=src['previous'],source=digest(Path(__file__)),
        parent=digest(INITIAL/'preview_a23.py'),validation=val,historical=field,
        comparisons=['vision_features','temporal_features','joint_output_and_mode','jaw_memory'],
        quantiles=[0,50,95,99,100],all_predictions_and_traces_identical=True,hardware_commands=0,
        mock_targets=goals,decoded_mm=packets,pipeline=pipeline,peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20)
    record(D/'comparison.json',report)
    print('PASS entire comparison',val['count'],field['count'],field['changed'],flush=True)


if __name__=='__main__':
    check()
