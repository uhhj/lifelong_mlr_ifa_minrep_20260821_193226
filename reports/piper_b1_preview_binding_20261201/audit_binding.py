from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
sys.path.insert(0, str(work))
from stop_link import BINDING, check_path, snapshot

observed, silent = snapshot()
stored = json.loads(BINDING.read_bytes()) if BINDING.exists() else {}
code = work / "stop_link.py"
link, = json.loads(subprocess.check_output(["/usr/sbin/ip", "-j", "-d", "link", "show", "dev", "can0"]))
can = link["linkinfo"]["info_data"]
try:
    check_path(allow_listen_only=True)
except RuntimeError as exc:
    preflight_error = str(exc)
else:
    preflight_error = None
print(json.dumps(dict(observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                      ifindex_live=observed["ifindex"], ifindex_saved=stored.get("ifindex"),
                      fields_match={k: v == stored.get(k) for k, v in observed.items()},
                      saved_exists=bool(stored), listen_only=silent, can_state=can["state"],
                      bitrate=can["bittiming"]["bitrate"], preflight_error=preflight_error,
                      preflight_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
                      saved_binding_sha256=hashlib.sha256(BINDING.read_bytes()).hexdigest() if stored else None),
                 ensure_ascii=False, indent=2))
