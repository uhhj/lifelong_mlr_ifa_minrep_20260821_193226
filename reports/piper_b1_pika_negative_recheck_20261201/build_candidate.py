"""Build an offline revision of the existing B1 Pika recovery path."""

import hashlib
import json
from pathlib import Path
import sys


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one edit point: {before!r}")
    return text.replace(before, after, 1)


def patch_usb(text):
    changes = [
        ("def checked_feedback(rows, cursor, low, high, codes, recoveries=None):",
         "def checked_feedback(rows, cursor, low, high, codes, recoveries=None, *, review_negative=False):"),
        ("        zero = width == 0 and low > 0",
         """        zero = width == 0 and low > 0
        negative = (review_negative and low > 0 and width is not None
                    and math.isfinite(width) and width < 0)"""),
        ("        if recoveries is not None and i > 0 and (partial or zero):",
         "        if recoveries is not None and i > 0 and (partial or zero or negative):"),
        ("""            if candidate:
                if i + 1 == len(rows):
                    if time.monotonic() - stamp < FRAME_CONFIRM_S:
                        return accepted, True
                else:
                    after = rows[i + 1]
                    validate(after, low, high, codes)
                    if (0 <= after[0] - stamp <= FRAME_CONFIRM_S
                            and abs(after[1] - before[1]) <= FRAME_RETURN_BAND_MM):
                        recoveries.append(dict(kind='decode' if partial else 'zero',
                                               stamp=stamp, before_mm=before[1], after_mm=after[1]))
                        continue""",
         """            if candidate:
                deadline = stamp + FRAME_CONFIRM_S
                if i + 1 == len(rows):
                    if time.monotonic() < deadline:
                        return accepted, True
                    if negative:
                        raise ValueError('Pika 负开度反馈复核超时（25 ms）')
                else:
                    after = rows[i + 1]
                    validate(after, low, high, codes)
                    if negative and (after[0] > deadline or time.monotonic() > deadline):
                        raise ValueError('Pika 负开度反馈复核超时（25 ms）')
                    # For a negative value, require a separately timestamped return.
                    timely = stamp < after[0] <= deadline if negative else 0 <= after[0] - stamp <= FRAME_CONFIRM_S
                    if timely and abs(after[1] - before[1]) <= FRAME_RETURN_BAND_MM:
                        kind = 'decode' if partial else 'negative' if negative else 'zero'
                        recoveries.append(dict(kind=kind, stamp=stamp, before_mm=before[1], after_mm=after[1]))
                        continue"""),
    ]
    for before, after in changes:
        text = replace_once(text, before, after)
    return text


def patch_gripper(text):
    edits = [
        ("                rows, self.cursor, *self.bounds, codes, self.recoveries)",
         "                rows, self.cursor, *self.bounds, codes, self.recoveries, review_negative=not self.enabling)"),
        ("""    def drain(self, state):
        self._update()
        after = state.widths[-1][0] if state.widths else -1""",
         """    def drain(self, state):
        self._update()
        self._publish(state)

    def _publish(self, state):
        after = state.widths[-1][0] if state.widths else -1"""),
        ("    def verify_feedback(self):", "    def verify_feedback(self, state=None):"),
        ("""        return width

    def command(self, width):""",
         """        if state is not None:
            # Publish the checked sample without making a second USB read decision.
            self._publish(state)
        return width

    def command(self, width):"""),
        ("    def command_once(self, width):", "    def command_once(self, width, *, deadline_ns=None):"),
        ("        start = self.verify_feedback()\n        if time.monotonic_ns() < self.ready_after_ns:",
         """        start = self.verify_feedback()
        now = time.monotonic_ns()
        if deadline_ns is not None and now > deadline_ns:
            raise ValueError('USB 反馈复核后夹爪目标已过期')
        if now < self.ready_after_ns:"""),
    ]
    for before, after in edits:
        text = replace_once(text, before, after)
    return text


def patch_runner(text):
    text = replace_once(text, """                    self.gripper.verify_feedback()
                    self.arm.drain(self.state)
                    self.gripper.drain(self.state)""", """                    self.arm.drain(self.state)
                    self.gripper.verify_feedback(self.state)""")
    text = replace_once(text, """                self.gripper.verify_feedback()
                self.gripper.drain(self.state)
                now=time.monotonic_ns()""", """                self.gripper.verify_feedback(self.state)
                now=time.monotonic_ns()""")
    return replace_once(text, "                        self.gripper.command_once(goal)",
                        "                        self.gripper.command_once(goal, deadline_ns=stamp+FRESH_NS)")


def assemble(root, dest):
    measured = json.loads((root/"b1_pika_negative_cases_private.json").read_bytes())
    original = root/"gate1127/original"
    sources = {"manual_sdk.py": original/"manual_sdk.py", "b1_gripper.py": original/"b1_gripper.py",
               "runner.py": root/"b1_height_preview_1201/payload/runner.py"}
    patch = {"manual_sdk.py": patch_usb, "b1_gripper.py": patch_gripper, "runner.py": patch_runner}
    dest.mkdir(parents=True,exist_ok=True)
    result = {}
    for name, path in sources.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == measured["installed_hashes"][name]
        updated = patch[name](path.read_text(encoding="utf8"))
        compile(updated,name,"exec")
        target = dest/name
        target.write_text(updated,encoding="utf8",newline="\n")
        result[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    print(json.dumps(assemble(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
