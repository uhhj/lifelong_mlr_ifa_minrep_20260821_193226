"""Measure pull-onset latency in the existing B3 offline replay (one vote per test episode)."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

MODELS = {"153204": "C05 noise", "151807": "C10 full"}

def first_pair(series, column, threshold):
    # Replay strides by 4 frames at 30 Hz. Exclude pairs separated by missing windows.
    for a,b in zip(series,series[1:]):
        if (0.10 < b[0] - a[0] < 0.18 and a[column] > threshold
                and b[column] > threshold):
            return a[0]
    return None

def audit(path):
    data = json.loads(path.read_bytes())
    out = {"replay_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "time_zero": "successful demonstration visual closing annotation",
           "replay_stride_frames": 4, "horizon_target_index": 7, "models": {}}
    for source,name in MODELS.items():
        per_episode=[]
        for ep in data[source]["reference_and_test"]:
            if ep["split"] != "test":
                continue
            s = ep["series"]
            assert s[0][0] == 0 and all(a[0] < b[0] for a,b in zip(s,s[1:]))
            per_episode.append(dict(rank=ep["rank"], onset_positive_s=first_pair(s,1,0),
                            onset_above_5mm_s=first_pair(s,1,5),
                            measured_future_above_5mm_s=first_pair(s,3,5)))
        assert len(set(x["rank"] for x in per_episode))==len(per_episode)==8
        summary={}
        for key in ("onset_positive_s","onset_above_5mm_s","measured_future_above_5mm_s"):
            values=[x[key] for x in per_episode if x[key] is not None]
            summary[key]=dict(episodes=len(values),minimum=min(values),median=round(median(values),5),maximum=max(values))
        out["models"][name]={"test_episodes":per_episode,"summary":summary}
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model_replay",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    result=audit(a.model_replay)
    a.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps({k:v["summary"] for k,v in result["models"].items()}))
