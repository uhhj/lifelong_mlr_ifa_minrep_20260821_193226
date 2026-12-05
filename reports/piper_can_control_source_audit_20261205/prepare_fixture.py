import sys
from pathlib import Path

old, output=map(Path,sys.argv[1:])
s=old.read_text(encoding="utf-8")
pairs=[
    ('    events, responses = [], []', '    events, responses = [], []'),
    ('    with ExitStack() as stack:\n        master, port', '    if case == "preview_stop_disabled":\n        fault = "axes_disabled"\n    with ExitStack() as stack:\n        master, port'),
    ('                if case == "preview_only" and ready:', '                if case == "preview_stop_disabled" and any("pred" in row for row in responses):\n                    send("stop")\n                    armed = True\n                elif case == "preview_only" and ready:'),
    ('            if end_now and not stopped:', '            if case == "cancel_after_confirm" and not stopped and "usb_current" in names:\n                send("stop")\n                stopped = True\n            if end_now and not stopped:'),
    ('if case in ("preview_only", "confirm_without_click", "cancel_confirm", "opening", "axes_disabled"):', 'if case in ("preview_only", "preview_stop_disabled", "confirm_without_click", "cancel_confirm", "opening", "axes_disabled"):'),
    ('assert bool(observed) == (case != "preview_only")', 'assert bool(observed) == (case not in ("preview_only", "preview_stop_disabled"))'),
    ('        if case in ("no_enable_ack", "success_during_startup"):', '        if case in ("no_enable_ack", "success_during_startup", "cancel_after_confirm"):'),
]
for before,after in pairs:
    assert before in s, before
    s=s.replace(before,after,1)
output.write_text(s,encoding="utf-8")
