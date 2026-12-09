"""Produce a separate, source-row-indexed B1 training audit on the recording host."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from masking import make_masks

# Audited endpoint cuts in original coordinates, inclusive. The two jaw adjustments
# take place after the gripper has cleared the dish and the block remains in it.
EXTRA_TAIL = {58:(182,'post_withdrawal_gap'),67:(226,'post_withdrawal_jaw_adjustment'),103:(192,'post_withdrawal_jaw_adjustment')}
# These changes occurred during normal withdrawal and remain separately visible.
GRIP_DURING_WITHDRAWAL = {5:191,8:200,14:239,51:205}

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')

def group(j):
    return '多摆位' if j<=29 else '纠偏' if j<=49 else '密集摆位'

def assemble(root,work):
    inventory=read(work/'source_identity.json')
    assert len(inventory)==119
    chosen=[]
    for v in inventory:
        folder=root/v['id']
        assert sha(folder/'alignment.jsonl')==v['alignment_sha256']
        assert sha(folder/'episode_summary.json')==v['summary_sha256']
        if v['task']=='B1' and v['outcome']=='success':chosen.append(v)
    chosen=chosen[::-1]
    assert len(chosen)==108
    can={r['id']:r for r in lines(work/'bus.jsonl')}
    tech={r['episode']:r for r in lines(work/'tech.jsonl')}
    vis=read(work/'visual_v2/visual.json')
    assert set(tech)==set(can)==set(vis)=={v['id'] for v in chosen}
    output=[];candidates=[]
    for rank,source in enumerate(chosen,1):
        eid=source['id'];rows=lines(root/eid/'alignment.jsonl')
        t=tech[eid];b=can[eid];v=vis[eid]
        assert t['source_alignment_sha256']==source['alignment_sha256'] and t['source_summary_sha256']==source['summary_sha256']
        assert b['independent']['alignment_sha256']==source['alignment_sha256']
        trim=dict(t['trim']);lo=t['first_valid_target'];hi=len(rows)-1
        if trim['initial_idle']:lo=trim['initial_idle'][1]+1
        if trim['terminal_idle']:hi=trim['terminal_idle'][0]-1
        if rank in EXTRA_TAIL:
            end,reason=EXTRA_TAIL[rank]
            assert v['stable_rows'][1]<end and t['events']['release']<end
            trim[reason]=[end+1,len(rows)-1]
            hi=min(hi,end)
        masks=make_masks(rows,lo,hi)
        retained_gaps=[z for z in t['gaps_over_80ms'] if lo<=z['left']<hi]
        reasons=list(t['errors'])
        if retained_gaps:reasons.append('camera_gap_over_80ms_in_task')
        if b.get('held') or any(k and k['flags'] for k in b['passive']['hold']):reasons.append('held_joint_jump')
        if (b['passive']['errors'] or b['passive']['status_faults'] or not b['passive']['status_frames']
            or not any(k and k['tested'] for k in b['passive']['hold'])
            or b['independent']['target_exact']!=t['valid_targets'] or b['independent']['feedback_exact']!=t['valid_feedback']):
            reasons.append('can_integrity')
        if v['status']!='blue_dish_stable' or v['possible_hand_rows']:reasons.append('visual_review')
        assert t['events']['closing'] is not None and lo<=t['events']['closing']<=t['events']['release']<=hi
        assert masks['ranges']['invalid_target_all']==t['invalid_target_ranges'] and masks['counts']['valid_pair_rows']==hi-lo+1
        recheck=dict(matches=t['valid_targets']==b['independent']['target_exact'] and t['valid_feedback']==b['independent']['feedback_exact'],
                     error_frames=b['passive']['errors'],fault_status_frames=b['passive']['status_faults'],hold_events=len(b['held']),
                     verified_targets=b['independent']['target_exact'],verified_feedback=b['independent']['feedback_exact'])
        r=dict(reverse_rank=rank,episode=eid,group=group(rank),original_task=source['task'],original_outcome=source['outcome'],source_hashes={x:source[x] for x in ('summary_sha256','alignment_sha256')},
               decision='defer' if reasons else 'accepted',reasons=reasons,raw_pairs=len(rows),valid_targets=t['valid_targets'],
               trim=trim,suggested_task_rows_inclusive=[lo,hi],training_rows_inclusive=None if reasons else [lo,hi],
               gaps_over_80ms=t['gaps_over_80ms'],retained_long_gap_left=[z['left'] for z in retained_gaps],
               events=t['events'],stable_blue_dish_rows=v['stable_rows'],terminal_block_visible=v['terminal_block_visible'],
               decoded_both_views=t['streams']['overhead']['checked']==t['streams']['wrist']['checked']==len(rows),
               stream_errors=t['errors'],max_skew_ms=t['camera_skew_max_ms'],can=recheck,
               gripper_change_during_withdrawal_from=GRIP_DURING_WITHDRAWAL.get(rank),mask=masks)
        output.append(r)
        if not reasons:
            candidates.append(dict(id=eid,reverse_rank=rank,group=r['group'],source_rows_inclusive=[lo,hi],
                                   valid_8x8_anchors=masks['ranges']['strict8x8'],valid_forward8_anchors=masks['ranges']['forward8'],
                                   optional_startup_anchor=masks['startup_anchor'],gripper_negative=masks['ranges']['gripper_negative'],
                                   gripper_terminal=masks['ranges']['gripper_terminal']))
    return output,candidates

def publish(root,work):
    output,candidates=assemble(root,work)
    folder=work/'results';folder.mkdir(exist_ok=False)
    dump(folder/'episode_audit.json',output);dump(folder/'train_candidates.json',candidates)
    print('episodes',len(output),'accepted',len(candidates))

if __name__=='__main__':publish(*map(Path,sys.argv[1:3]))
