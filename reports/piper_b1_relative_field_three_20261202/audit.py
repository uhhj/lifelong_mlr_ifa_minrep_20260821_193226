"""Keep compact episode outcomes and verify the deployed model and statements in the report."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def extract(private):
    full=read(private/'evidence.json')
    comparisons=read(private/'coordinate_comparison.json')
    result=[]
    for trial, geometry in zip(full,comparisons,strict=True):
        assert trial['session']==geometry['session']
        names=('session','started','stopped','sha','n','intent','intent_aligned','aligned','near','near_intent',
            'near_phases','pika_goals','negative_or_zero_width','pika_dropped','arm_ack','pika_disabled','detail',
            'model_gate_target_delta_mm','gate_block_excursion_mm','policy_block_excursion_mm','distinct_plans',
            'target_feedback_xy_mm','clip_deg_max','width_range','source_sha256')
        row={k:trial[k] for k in names}
        row['placement_statistics']=geometry['stats']
        row['first_plan_far_mm']=trial['first_plan']['step']
        row['landmarks']={k:{f:trial['landmarks'][k][f] for f in ('t','dist','z')}
                          for k in ('start','closest','first_intent','lowest','end')}
        result.append(row)
    return result


def verify(items, parent):
    expected=read(parent/'piper_b1_relative_station_20261202/relative_installation.json')['bundle_sha256']
    assert [r['n'] for r in items]==[187,188,189] and len({r['session'] for r in items})==3
    assert [r['intent'] for r in items]==[119,116,58] and [r['near'] for r in items]==[15,22,25]
    assert sum(r['near_phases'].get('hold_wrist',0) for r in items)==60
    assert sum(r['near_phases'].get('align_wrist',0) for r in items)==2
    for row in items:
        assert row['sha']==expected and row['arm_ack'] and row['pika_disabled']
        assert '6.3 秒结束' in row['detail']
        assert row['near_intent']==row['intent_aligned']==row['aligned']==row['pika_goals']==0
        assert row['pika_dropped']==row['negative_or_zero_width']==0
        assert abs(row['placement_statistics']['gap']['median']-row['model_gate_target_delta_mm']['median'])<1e-8
        assert row['first_plan_far_mm']>0
        assert row['landmarks']['closest']['dist']<=20<row['landmarks']['first_intent']['dist']
        assert row['landmarks']['closest']['t']<row['landmarks']['first_intent']['t']
    print(f"{len(items)} completed trials; {sum(r['n'] for r in items)} dispatched groups; "
          f"{sum(r['intent'] for r in items)} close-intent frames, zero in the 20 mm gate")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    outcome=here/'outcomes.json'
    data=extract(args.source) if args.source else read(outcome)
    verify(data,here.parent)
    if args.source:
        outcome.write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
