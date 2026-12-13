"""Complete interrupted training from committed epochs, then run the unchanged evaluation."""

import sys, os, time, subprocess, fcntl
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "code"))
from runner import ROOT, GROUPS, launch, log, read, digest

assert root == ROOT


def waiting(name):
    pid = root / (name + ".pid")
    if not pid.exists():
        return False
    path = Path("/proc", pid.read_text().strip(), "cmdline")
    try:
        return str(root).encode() in path.read_bytes()
    except FileNotFoundError:
        return False


def normal():
    log("waiting_for_initial_workers")
    while any(waiting(name) for name in ("train", "finish", "resume_M")):
        time.sleep(10)
    # The original parent reaps every worker before exiting. No live job shares this lock.
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for g in GROUPS:
            d = ROOT / "variants" / g
            w = d / "weights"
            s = read(w / "status.json")
            if s["stage"] == "complete":
                assert s["steps"] == 16050
                continue
            hist = read(w / "history.json")
            assert 0 < len(hist) <= 50 and hist[-1]["steps"] == len(hist) * 321
            assert read(d / "smoke/pass.json")["passed"]
            log("resume_from_checkpoint", group=g, epoch=len(hist), weight=digest(w / "latest.pt"))
            launch(g, "train")
            assert read(w / "status.json")["stage"] == "complete"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    if not (ROOT / "final_audit.json").exists():
        with (ROOT / "finish.log").open("a") as fout:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(ROOT / "code/finish5.py")],
                cwd=ROOT,
                env=env,
                stdout=fout,
                stderr=subprocess.STDOUT,
            )
            (ROOT / "finish.pid").write_text(str(proc.pid))
            assert proc.wait() == 0
    assert (ROOT / "final_audit.json").exists()
    log("locked_results_ready")
    with (ROOT / "postcheck.log").open("a") as fout:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(ROOT / "postcheck/postcheck.py"), str(ROOT)],
            cwd=ROOT,
            env=env,
            stdout=fout,
            stderr=subprocess.STDOUT,
        )
        (ROOT / "postcheck.pid").write_text(str(proc.pid))
        assert proc.wait() == 0
    log("postcheck_complete")


if __name__ == "__main__":
    with (root / "recovery" / "queue.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        normal()
