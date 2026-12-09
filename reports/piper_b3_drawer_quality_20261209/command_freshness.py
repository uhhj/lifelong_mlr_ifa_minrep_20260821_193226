"""Measure held command components independently of the composite target timestamp."""
import json,sys, math
from pathlib import Path
from statistics import median

def main(base):
    result=[]
    for path in sorted(base.glob('20261209_20*')):
        summary=path/'episode_summary.json'
        if not summary.is_file():continue
        m=json.loads(summary.read_bytes())
        if (m.get('task'),m.get('description'))!=('B3','拉开抽屉'):continue
        rows=[json.loads(line) for line in (path/'alignment.jsonl').read_bytes().splitlines()]
        first=rows[0]['sample_monotonic_ns']
        data=[]
        for i,r in enumerate(rows):
            q=r['target']
            if q is None:continue
            stamp=r['sample_monotonic_ns']
            j=(stamp-max(q['joint_bus_monotonic_ns']))/1e6
            g=(stamp-q['gripper_bus_monotonic_ns'])/1e6
            data.append((i,j,g,(stamp-first)/1e9))
        v=dict(clock=path.name[9:15],label=m['outcome'])
        for field,k in [('joints',1),('gripper',2)]:
            values=sorted(a[k] for a in data)
            over=[a for a in data if a[k]>250.]
            bursts=[]
            for i,_,_,t in over:
                if not bursts or i>bursts[-1][1]+1:bursts.append([i,i,round(t,3),round(t,3)])
                else:
                    bursts[-1][1]=i
                    bursts[-1][3]=round(t,3)
            v[field]={'median_ms':round(median(values),3),'p95_ms':round(values[math.ceil(len(values)*.95)-1],3),
                      'max_ms':round(values[-1],3),'over250_rows':len(over),'over250_spans':bursts}
        result.append(v)
    return result

if __name__=="__main__":
    print(json.dumps(main(Path(sys.argv[1]))))
