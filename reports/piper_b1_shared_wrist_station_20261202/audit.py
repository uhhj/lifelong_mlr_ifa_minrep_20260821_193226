"""Recompute installation fingerprints, replay counts and timing from the reviewed receipts."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def audit(folder):
    install = read(folder / 'installation.json')
    chosen = folder.parent / 'piper_b1_shared_wrist_replay_20261202'
    for name in ('shared_station.py', 'shared_approach.py'):
        assert digest(folder/name) == install['installed'][name]
    assert digest(chosen/'overhead_track.py') == install['installed']['overhead_track.py']
    assert digest(folder/'verification.json') == install['installed']['verified-'+install['profile']+'.json']
    for name, sizes in [('verification.json', [187,188,189]), ('installed_replay.json', [70,70,70])]:
        check = read(folder/name)
        assert check['profile']==install['profile'] and check['sha256']==install['sha256']
        assert check['replay_verified'] and check['dispatch_guard_verified']
        assert [r['frames'] for r in check['timing']] == sizes
        assert all(r['closes']==0 and r['over100']==0 and r['max_ms']<100 for r in check['timing'])
        assert all(r['shape']==[8,7] and r['mode']==r['expected_mode'] and r['error_mm']<.015 for r in check['windows'])
        print(name, sum(sizes), 'frames,', len(check['windows']), 'eight-step windows, max',
              round(max(r['max_ms'] for r in check['timing']),2), 'ms')
    assert install['prior_choices']==13
    guards=read(folder/'shared_guard_check.json')
    assert guards['preview_sends']==guards['low_target_sends']==0 and guards['gripper_intent_blocked']
    assert (guards['watchdog_ms'], guards['freshness_ms'])==(500,100)


if __name__=='__main__':
    audit(Path(__file__).resolve().parent)
