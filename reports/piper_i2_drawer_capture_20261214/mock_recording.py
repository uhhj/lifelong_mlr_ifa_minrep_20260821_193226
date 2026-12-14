"""Verify the real I2 service request and summary with mocked recording I/O."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import capture


class CaptureProbe:
    def __init__(self, root, task, stack):
        self.root = root
        self.task = task
        self.request = None
        self.node = None

    def call_service(self, start):
        done = SimpleNamespace(done=lambda: True, result=lambda: SimpleNamespace(success=True))
        def call(request):
            self.request = request
            return done
        self.client = SimpleNamespace(call_async=call)
        self.wait = lambda ready: None
        capture.OfficialRecorder.service(self, start)
        assert self.request.task_name == self.request.task_id == "I2"
        assert self.request.task_descriptions == "拉开抽屉，放入木块，关上抽屉"
        assert json.loads(self.request.instructions) == ["拉开抽屉，放入木块，关上抽屉"]
        return self.request.task_descriptions

    def start(self):
        self.call_service(True)
        return 1

    def stop(self):
        self.call_service(False)

    def publish(self, *sample):
        pass


class Demo:
    def __init__(self, *args):
        self.sent = False

    def samples(self, *args):
        if not self.sent:
            self.sent = True
            yield (2, {}, {}, {})


if __name__ == "__main__":
    # Preserve the real service method while replacing hardware-facing creation.
    from unittest.mock import Mock
    real_service = capture.OfficialRecorder.service
    CaptureProbe.service = real_service
    with TemporaryDirectory() as directory:
        project = Path(directory)
        panel=SimpleNamespace(end=SimpleNamespace(is_set=lambda:True),end_at_ns=3,started=lambda *a:None,
                              sample=lambda *a:None,outcome="s")
        def disallow_can(*args):
            raise AssertionError("unexpected CAN setup")
        with patch.multiple(capture, active_run=lambda p:Path("fixture"), prepare_capture_link=disallow_can,
                            Live=Demo, OfficialRecorder=CaptureProbe, persisted_samples=lambda p:1, LOG_SETTLE_NS=100_000), \
                patch.multiple(capture.rclpy, init=Mock(), shutdown=Mock(), spin_once=Mock()), redirect_stdout(io.StringIO()):
            destination,result=capture.record(project,"I2",cameras={},panel=panel)
        summary=json.loads((destination/"episode_summary.json").read_bytes())
        assert summary==result and (summary["task"],summary["description"],summary["outcome"])==("I2","拉开抽屉，放入木块，关上抽屉","success")
        print(json.dumps(dict(ros_request="pass",saved_summary="pass",task=summary["task"],description=summary["description"],mocked=True),ensure_ascii=False))
