"""Install only the verified profile and its adapter in the existing console."""

from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


KEY = 'B1-ode50-spatial-20261201'
NEW_MODULES = ('spatial_ode_trial.py', 'spatial_trial_guard.py', 'spatial_policy.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(source, target, mode):
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.' + target.name, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(source.read_bytes())
        stream.flush()
    try:
        tmp.chmod(mode)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main(stage, live, old_profiles, old_runner):
    work = live.parent
    assert stage.parent == work and stage != live
    manifest = json.loads((stage / 'profiles.install.json').read_bytes())
    original = json.loads((live / 'profiles.json').read_bytes())
    assert KEY not in original and {k: v for k, v in manifest.items() if k != KEY} == original
    profile = manifest[KEY]
    evidence_name = f'verified-{KEY}.json'
    evidence = json.loads((stage / evidence_name).read_bytes())
    assert evidence['profile'] == KEY and evidence['sha256'] == profile['sha256']
    assert len(evidence['windows']) >= 3 and all(
        row['joint_error_deg'] <= .001 and row['grip_error_mm'] <= .001 and row['shape'] == [8, 7]
        and row['policy_ms_max'] < 100 and row['includes_image_archive']
        for row in evidence['windows'])
    guard = json.loads((stage / 'spatial_guard_check.json').read_bytes())
    assert guard['preview_sends'] == guard['low_target_sends'] == 0 and guard['gripper_intent_blocked']
    assert sha(stage / 'spatial_policy.py') == profile['alignment']['spatial_code_sha256']
    for name, expected in profile['alignment']['station_files'].items():
        assert sha((stage if name in NEW_MODULES else live) / name) == expected

    previous = ('profiles.json', 'runner.py')
    backup = work / 'offline_diagnostics' / ('b1_console_before_spatial_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    lockfile = work.parent / 'synchronized_capture' / 'recorder.lock'
    with lockfile.open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sha(live / 'profiles.json') == old_profiles and sha(live / 'runner.py') == old_runner
        assert not any((live / name).exists() for name in (*NEW_MODULES, evidence_name))
        backup.mkdir(mode=0o700)
        for name in previous:
            shutil.copy2(live / name, backup / name)
        modes = {n: (live / n).stat().st_mode & 0o777 for n in previous}
        files = [*((n, n) for n in NEW_MODULES), (evidence_name, evidence_name),
                 ('runner.py', 'runner.py'), ('profiles.install.json', 'profiles.json')]
        installed = []
        try:
            for src, dst in files:
                replace(stage / src, live / dst, modes.get(dst, 0o644))
                installed.append(dst)
                assert sha(stage / src) == sha(live / dst)
        except BaseException:
            # Remove the new choice first, then restore the original runner.
            for name in previous:
                replace(backup / name, live / name, modes[name])
            for name in installed:
                if name not in previous:
                    (live / name).unlink(missing_ok=True)
            raise
        outcome = dict(profile=KEY, bundle_sha256=profile['sha256'], weights_sha256=profile['alignment']['base_sha256'],
                       installed_at=datetime.now().astimezone().isoformat(), backup=str(backup),
                       installed_sha256={n: sha(live / n) for n in installed},
                       former_options_preserved=len(original), installation_hardware_access=False)
        (stage / 'installed.json').write_text(json.dumps(outcome, indent=2) + '\n')
        print(json.dumps(outcome), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
