"""Recompute the B1 deployment receipts without a device or model file."""
import ast
import hashlib
import json
from pathlib import Path


def verify(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    def digest(name):
        return hashlib.sha256((root/name).read_bytes()).hexdigest()

    p=read('policy_receipt.json')
    desktop=read('desktop_verification.json')
    gui=read('joint_installation.json')
    pose=read('pose_selection.json')
    sim=read('recorded_smoke.json')
    previous=read('baseline.json')
    selection=read('../piper_b1_train50_d_20261209/selection.json')
    assert p['checkpoint_sha256']==selection['weight']==desktop['weight_sha256']
    assert desktop['saved_epoch']==selection['epoch']==25
    assert p['formal_station_files']['b1_d25_policy.py']==digest('b1_d25_policy.py')
    assert p['original_profiles_preserved'] and (p['old_profile_count'],p['new_profile_count'])==(6,7)
    assert {k:v['profile_sha256'] for k,v in previous['prior_profiles'].items()}==desktop['sha_original_profiles']
    assert previous['main_sha']==desktop['upper_entry_sha256']
    assert previous['desktop_sha']==desktop['station_desktop_sha256']
    assert previous['previous_joint_sha']==gui['before_window']
    rows=p['episodes']
    assert len(rows)==8 and len({r['episode_id'] for r in rows})==8
    assert sum(r['windows'] for r in rows)==p['windows']==1330
    assert sum(r['original_camera_pairs'] for r in rows)==p['original_pairs']==1485
    assert sum(r['rollout_blocks'] for r in rows)==p['rollout_blocks']==180
    assert sum(r['rollout_steps'] for r in rows)==sum(r['gripper_binary_matches'] for r in rows)==1440
    assert max(r['max_pos_mm'] for r in rows)<1e-12 and max(r['max_rot_deg'] for r in rows)<1e-12
    assert max(r['max_width_mm'] for r in rows)==0
    mock=p['simulated_io']
    assert mock['actual_position_targets_mm']==[70,30,70] and mock['gripper_midpoint_mm']==50
    assert mock['preview_can_writes']==mock['preview_usb_writes']==0
    for module,expected in gui['new_hash'].items():
        assert digest(module)==expected
    assert desktop['joint_module_sha256']==gui['new_hash']['scripts/joint_control_window.py']
    tree=ast.parse((root/'scripts/b1_start_pose.py').read_bytes())
    goal=list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign))))
    assert goal==pose['target_mdeg']==gui['smoke']['buttons']['B1']['target_mdeg']
    assert (pose['records'],pose['reverse_rank'],pose['nearest_other'])==(20,72,5)
    assert pose['observed_feedback_mdeg'][4]==70270 and goal[4]==70000
    assert gui['smoke']['open_sends']==gui['smoke']['device_commands']==sim['device_commands']==0
    assert sim['match_original'] and len(sim['simulations'])==4
    for trial in sim['simulations'].values():
        assert trial['final_mdeg']==goal and trial['j5_max_mdeg']==70000
    assert desktop['profile']==p['profile'] and desktop['station_mode']=='idle' and desktop['verified_native']
    assert desktop['upper_main_windows']==1 and desktop['upper_main_refreshed']
    assert desktop['upper_device_files']==[] and desktop['upper_nonunix_sockets']==desktop['station_children']==desktop['upper_child_count']==0
    print(json.dumps(dict(model=p['profile'],windows=p['windows'],steps=1440,manual_target_mdeg=goal),ensure_ascii=False))


if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
