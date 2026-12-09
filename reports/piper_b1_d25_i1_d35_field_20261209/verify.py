"""Cross-check executed trial counts, field outcomes, USB intervals, and interrupted histories."""
import json
from pathlib import Path


def main(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    b=read('b1_visual.json')
    i=read('i1_visual.json')
    r=read('comparison.json')
    t={v['time']:v for v in read('telemetry.json')}
    times={k:start for k,start,end in read('execution_times.json') if start<end}
    trajectories={v['time']:v for task in r.values() for v in task['field']}
    assert set(t)==set(times)==set(trajectories) and len(t)==11
    for x in b['execution_rows']:
        k=x['time']
        assert x['log_sha256']==t[k]['source_hash'] and x['executed_predictions']==t[k]['sent_count']
        assert x['start_to_end_s']==t[k]['wall_execution_s']
    for x in i['episodes']:
        k=x['session_clock']
        assert times[k][11:23]==x['execute_clock']
        assert x['source_log_sha256']==t[k]['source_hash'] and x['sent_steps']==t[k]['sent_count']
    for k,v in t.items():
        assert v['complete_arm_dispatches']==v['sent_count']==trajectories[k]['action_rows']
        assert v['source_hash']==trajectories[k]['source_sha256']
        moves=v['gripper_goal_changes']
        assert all(m['target']==(30 if m['input_width_mm']<50 else 70) for m in moves)
        assert all(0<=m['t']<=v['wall_execution_s'] for m in moves)
    assert [v['time'] for v in b['execution_rows'] if v['final_task_success']]==['165116']
    assert [v['session_clock'] for v in i['episodes'] if v['outcome']=='success']==['225647','230747','230913']
    assert i['success_confirmed_by_full_video']==2 and i['success_confirmed_by_operator_for_missing_terminal_video']==1
    assert len(r['I1']['field'])==7 and len(r['B1']['field'])==4 and len(r['B1']['preview_only_times'])==3
    unclosed=[k for k,v in t.items() if not any(m['target']==30 for m in v['gripper_goal_changes'])]
    assert set(unclosed)=={'164709','164921','165010','225951','230243','230603'}
    gaps={v['time']:v['interruption'] for v in r['B1']['field'] if 'interruption' in v}
    assert set(gaps)=={'164921','165116'} and all(g['history_lengths']==[8,1] for g in gaps.values())
    assert all(66<g['window_end_gap_ms']<67 and g['final_skew_ms']<10 for g in gaps.values())
    last=t['165116']['gripper_goal_changes']
    assert [m['target'] for m in last]==[70,30,70,30] and .129<last[-1]['t']-last[-2]['t']<.134
    for task,max_distance in [('I1',1.07),('B1',.45)]:
        train=r[task]['training']
        assert train['reference_close']==train['reference_release']==train['training_episodes']==50
        assert 0<train['between_field_starts_max_tcp_mm']<max_distance
    print('B1 1/4, I1 3/7. Verified shared source identities, USB goals, visual outcomes and two interrupted histories.')


if __name__=='__main__':main(Path(__file__).resolve().parent)
