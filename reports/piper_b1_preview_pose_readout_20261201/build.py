"""Preserve B1 feedback readout outside the verified execution start window."""

import hashlib
from pathlib import Path
import sys


BASELINE = "4be44c820e3afb7b95f0a8abe95b8ac5cee253b5d9e7cfb0d895b8e084047203"


def candidate(data):
    if hashlib.sha256(data).hexdigest() != BASELINE:
        raise ValueError("Unexpected B1 runner baseline")
    source = data.decode("utf8")
    edits = (
        ('        last_display=0\n        last_wait=0',
         '        show_b1_start_pose = task == B1_WRIST_GRIP and not height_only\n'
         '        last_display=0\n        last_wait=0'),
        ('                if confirmed_at and now>=confirm_deadline:',
         '''                if show_b1_start_pose and not state.active and now-last_display>=200_000_000:
                    measured = state.observation(now)
                    outside = outside_start(measured, profile) if measured is not None else []
                    if outside:
                        session.latest = None
                        send(ui, dict(q=measured, ready=False,
                                      text="只读预览 · 起姿超出示教范围："+"，".join(outside)))
                        last_display = now
                if confirmed_at and now>=confirm_deadline:'''),
        ('                        if feedback_ns:\n                            g = next(',
         '''                        if show_b1_start_pose and not state.active and q is not None and outside_start(q, profile):
                            # An invalid preview pose is feedback only. The inference worker
                            # clears its history on an empty query and resumes on valid feedback.
                            session.latest = None
                            query.update(q=None, feedback_ns=None)
                        elif feedback_ns:
                            g = next('''),
        ('                        if q is None and not state.active and now-last_wait>NS:',
         '''                        if (q is None and not state.active and now-last_wait>NS
                                and (not show_b1_start_pose or now-last_display>=200_000_000)):'''),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Unexpected B1 runner structure")
        source = source.replace(old, new)
    compile(source, "runner.py", "exec")
    return source.encode("utf8")


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_bytes(candidate(source.read_bytes()))
