"""Exercise logging failures against the capture class with a deterministic pixel source."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import errno
import json
import math
import os
import threading
import time
import sys


def smoke(staged):
    sys.path.insert(0, str(staged))
    import cameras
    import camera_timing as timing
    import numpy as np

    class Capture:
        def __init__(self, *args):
            self.seq = 0
        def isOpened(self): return True
        def set(self, *args): return True
        def release(self): pass
        def read(self):
            time.sleep(.002)
            self.seq += 1
            return True, np.zeros((4, 4, 3), dtype=np.uint8)
        def get(self, prop):
            if self.seq % 3 == 0:
                raise RuntimeError("missing driver timestamp")
            return math.nan if self.seq % 3 == 1 else math.inf

    def run(path):
        camera = cameras.CameraStream({"device": "/dev/fake"}, timing_log=path)
        try:
            deadline = time.monotonic() + 2
            while len(camera.frames()) < 20 and time.monotonic() < deadline:
                time.sleep(.005)
            assert len(camera.frames()) >= 20 and camera.error is None
        finally:
            camera.close()

    with TemporaryDirectory() as directory, patch.object(cameras.cv2, "VideoCapture", Capture):
        root = Path(directory)
        with patch.object(timing, "MetadataReader", side_effect=OSError(errno.ENODEV, "test missing metadata")):
            run(root / "absent.jsonl")
            absent = [json.loads(l) for l in (root/"absent.jsonl").read_bytes().splitlines()]
            frames = [r for r in absent if r["kind"]=="frame"]
            assert all(r["device_frame_counter"] is None and r["v4l2_timestamp_us"] is None for r in frames)
            run(root / "nonexistent" / "unwritable.jsonl")
        with patch.object(timing, "TimingLog", side_effect=OSError(errno.EIO, "initialization error")):
            run(root / "init.jsonl")
        # Fail writes during the session, after metadata initialization and a successful open.
        if Path("/dev/full").is_char_device():
            with patch.object(timing, "MetadataReader", side_effect=OSError(errno.ENODEV,"test missing metadata")),                  patch.object(Path, "open", lambda *a, **k: open("/dev/full", "w", buffering=1)):
                run(root / "diskfull.jsonl")
        else:
            raise RuntimeError("Linux /dev/full is required by this fixture")
        return dict(missing_meta_captured=len(frames), invalid_buffer_timestamps_stored_as_null=True,
                    unreadable_path_capture_continued=True, disk_full_capture_continued=True,
                    metadata_init_failure_capture_continued=True)


if __name__ == "__main__":
    print(json.dumps(smoke(Path(sys.argv[1]))))
