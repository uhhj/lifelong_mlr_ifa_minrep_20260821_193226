"""Run the installed Tk recording path with synthetic RGB/joints and the real ROS writer."""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch

import numpy as np
import capture
import capture_panel as panel


class Camera:
    error = ''

    def __init__(self, level, epoch):
        self.image = np.full((48, 64, 3), level, dtype=np.uint8)
        self.epoch = epoch
        self.ready = False

    def frames(self):
        if not self.ready:
            return []
        last = (time.monotonic_ns() - self.epoch) // 33_333_333
        return [dict(image=self.image, sequence=i + 1, host_monotonic_ns=self.epoch + i * 33_333_333)
                for i in range(max(0, last - 22), last + 1)]

    def latest(self):
        return next(iter(self.frames()[-1:]), None)


class Timeline:
    @property
    def watermark(self):
        return time.monotonic_ns()

    def observation_at(self, stamp):
        return dict(sample_monotonic_ns=stamp, joints_rad=[0.0] * 6, gripper_mm=40)

    command_at = observation_at


def main(project):
    assert os.environ['ROS_LOCALHOST_ONLY'] == '1' and os.environ['ROS_DOMAIN_ID'] != '82'
    assert not os.path.samefile('/tmp/.X11-unix/X' + os.environ['DISPLAY'].split(':')[1].split('.')[0],
                                '/tmp/.X11-unix/X0')
    root = tk.Tk()
    session = panel.Session(project, capture)
    epoch = time.monotonic_ns()
    cameras = {role: Camera(i * 80, epoch) for i, role in enumerate(('external', 'wrist'), 1)}
    failures, audit = [], []
    folder = project / 'agilex_data_tools/recordings'

    def all_widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from all_widgets(child)

    def snapshots():
        return sorted(folder.glob('*/episode_summary.json'))

    def scenario():
        widgets = list(all_widgets(root))
        b = {w.cget('text'): w for w in widgets if isinstance(w, ttk.Button)}
        combo = next(w for w in widgets if isinstance(w, ttk.Combobox))
        labels = [w for w in widgets if isinstance(w, ttk.Label)]

        def text_contains(s):
            return any(s in w.cget('text') for w in labels)

        def wait_until(predicate):
            deadline = time.monotonic() + 15
            while not predicate():
                assert time.monotonic() < deadline, [w.cget('text') for w in labels]
                yield 30

        def key(press, delta=0):
            target = root.focus_get()
            assert target is not None
            stamp = int(time.monotonic() * 1000) + delta
            target.event_generate('<KeyPress-space>' if press else '<KeyRelease-space>', time=stamp & 0x7fffffff)

        def repeat_pair():
            stamp = int(time.monotonic() * 1000) & 0x7fffffff
            for kind in ('KeyRelease', 'KeyPress'):
                root.focus_get().event_generate(f'<{kind}-space>', time=stamp)

        def tap():
            key(True)
            yield 90
            key(False)
            yield 115

        combo.focus_force()
        yield 120
        yield from tap()
        assert not list(folder.glob('*')) and b['开始录制'].instate(['disabled'])
        for camera in cameras.values():
            camera.ready = True
        yield from wait_until(lambda: b['开始录制'].instate(['!disabled']))
        yield 260
        key(True)
        yield from wait_until(lambda: text_contains('录制中　'))
        for _ in range(5):
            repeat_pair()
            key(True)
            yield 100
        assert not session.end.is_set()
        key(False)
        yield 450
        b['失败结束'].focus_force()
        yield from tap()
        cutoff = session.end_at_ns
        assert cutoff is not None
        yield from wait_until(lambda: text_contains('已保存（成功）'))
        audit.append(('success', cutoff))

        yield from tap()
        yield from wait_until(lambda: text_contains('录制中　'))
        yield 600
        b['成功结束'].focus_force()
        key(True)
        assert session.end.is_set()
        for _ in range(12):
            repeat_pair()
            yield 100
        assert not session.label_ready.is_set() and text_contains('松脚保存为失败')
        key(False)
        cutoff = session.end_at_ns
        yield from wait_until(lambda: text_contains('已保存（失败）'))
        audit.append(('failed', cutoff))
        assert len(snapshots()) == 2

        b['开始录制'].invoke()
        yield from wait_until(lambda: text_contains('录制中　'))
        yield 700
        b['中止本条'].invoke()
        cutoff = session.end_at_ns
        yield from wait_until(lambda: text_contains('已保存（中止）'))
        audit.append(('aborted', cutoff))
        for file, (outcome, cutoff) in zip(snapshots(), audit, strict=True):
            result = json.loads(file.read_text())
            rows = [json.loads(line) for line in (file.parent / 'alignment.jsonl').read_text().splitlines()]
            count = capture.persisted_samples(file.parent)
            assert result['outcome'] == outcome and result['task'] == 'B1'
            assert 0 < count == len(rows) == result['pairs'] == result['valid_targets'] == result['valid_feedback']
            assert max(row['sample_monotonic_ns'] for row in rows) <= cutoff
            print(outcome, 'frames', count, 'all_at_or_before_pedal_stop', flush=True)
        root.destroy()

    it = scenario()

    def step():
        try:
            delay = next(it)
        except StopIteration:
            return
        except Exception as exc:
            failures.append(exc)
            root.destroy()
            return
        root.after(delay, step)

    def forbidden(*_):
        raise AssertionError('hardware entry reached')

    def tail(*_):
        return SimpleNamespace(timeline=Timeline(), read=lambda **kw: (), close=lambda: None)

    def callback_error(kind, exc, tb):
        failures.append(exc)
        root.destroy()

    root.report_callback_exception = callback_error
    root.after(180, step)
    with (patch.object(tk, 'Tk', return_value=root), patch.object(panel, 'Session', return_value=session),
          patch.object(capture, 'open_cameras', return_value=cameras),
          patch.object(capture, 'active_run', return_value=project / 'simulated'),
          patch.object(capture, 'is_bound', return_value=True), patch.object(capture, 'TimelineTail', tail),
          patch.object(capture, 'prepare_capture_link', forbidden), patch.object(capture, 'DirectTail', forbidden),
          patch.object(capture, 'CameraStream', forbidden)):
        panel.show(project, capture)
    if failures:
        raise failures[0]
    assert len(audit) == 3


if __name__ == '__main__':
    main(Path(sys.argv[1]))
