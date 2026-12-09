"""Apply the live pairing function to the available endpoint history of both interrupted trials."""
import ast
import hashlib
import json
from pathlib import Path
import argparse


def rd(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def ms(x):
    return round(x / 1_000_000, 4)


def run(station,logs):
    source=station/'i1_schedule.py'
    compiled=ast.parse(source.read_bytes())
    names={'stamp_of','seq_of','synchronized','latest_window'}
    nodes = [n for n in compiled.body if isinstance(n,(ast.Assign,ast.FunctionDef))
             and (isinstance(n,ast.Assign) or n.name in names)]
    module={}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),module)
    stamp=module['stamp_of']
    sequence=module['seq_of']
    skew_ns=module['SKEW_NS']
    rows=[]
    for tag in ('164921','165116'):
        p,=logs.glob('20261209_'+tag+'*D25*.jsonl')
        d=p.with_suffix('')
        items=rd(d/'inputs.jsonl')
        commands=rd(p)
        a,b=items[-2:]
        assert [len(q['window']) for q in (a,b)]==[8,1] and b['plan']['ready'] is False
        assert '八帧' in commands[-1]['detail']
        # The archive records synchronized windows only. Raw frames never selected by a window
        # have no camera timestamp in this data and must remain explicitly unknown.
        per_role={role:{} for role in ('external','wrist')}
        for r in items:
            for w in r['window']:
                for role,frame in w['cameras'].items():
                    prior=per_role[role].setdefault(frame['sequence'],frame)
                    assert prior==frame
        prev=tuple(a['cameras'][role]['sequence'] for role in per_role)
        end=tuple(b['cameras'][role]['sequence'] for role in per_role)
        ring=[[f for idx,f in sorted(per_role[role].items()) if (last-60)<idx<=last] for role,last in zip(per_role,end)]
        tail=module['latest_window'](ring,prev)
        assert [sequence(pair) for pair in tail]==[end] and [stamp(pair) for pair in tail]==b['history']
        back=[]
        for k in range(8):
            target=[idx-k for idx in end]
            A,W=[table.get(idx) for (_,table),idx in zip(per_role.items(),target)]
            sk=None if A is None or W is None else ms(A['host_monotonic_ns']-W['host_monotonic_ns'])
            back.append(dict(k=k,archived_pair=bool(A and W),overhead_minus_wrist_ms=sk,
                             breaks_20ms=None if sk is None else abs(sk)>20))
        assert any(r['breaks_20ms'] for r in back[1:])
        camera={}
        for role in per_role:
            x=a['cameras'][role];y=b['cameras'][role]
            camera[role]=dict(seq_step=y['sequence']-x['sequence'],
                finish_gap_ms=ms(y['host_monotonic_ns']-x['host_monotonic_ns']),
                last_read_ms=ms(y['host_monotonic_ns']-y['read_started_monotonic_ns']),
                prev_end_to_next_start_ms=ms(y['read_started_monotonic_ns']-x['host_monotonic_ns']))
        rows.append(dict(session_clock=tag,source_input_sha256=hashlib.sha256((d/'inputs.jsonl').read_bytes()).hexdigest(),
            replay_history=len(tail),camera=camera,pair_gap_ms=ms(b['stamp']-a['stamp']),
            end_pair_skew_ms=ms(b['skew_ns']),age_at_prediction_ms=ms(b['predicted_ns']-b['stamp']),
            archive_lookup=back,mode=b['mode_at_query']))
    return dict(schedule_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.station, args.logs), indent=2))
