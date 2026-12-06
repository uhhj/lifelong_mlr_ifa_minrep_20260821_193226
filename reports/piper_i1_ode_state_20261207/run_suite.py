"""Verify I1 v2, smoke-test, then run the three matched offline ODE arms."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


GROUPS = ("clean", "noise", "zero")


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def gpu_memory():
    args = ["nvidia-smi", "--query-gpu=index,memory.free,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(args, text=True, timeout=10)
    return {int(values[0]): dict(free_mib=int(values[1]), used_mib=int(values[2]), utilization_pct=int(values[3]))
            for values in (line.split(",") for line in output.splitlines())}


def owned_cache_builder(run):
    receipt = run / "cache_launch.json"
    if not receipt.is_file():
        return False
    pid = int(json.loads(receipt.read_bytes())["pid"])
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return os.fsencode(run / "code/data.py") in args and b"build" in args


def run_logged(args, log, env):
    with log.open("a", encoding="utf-8") as output:
        output.write(f"\n[{timestamp()}] {Path(args[3]).name} started\n")
        output.flush()
        subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, check=True)


def run_suite(options):
    run = options.run.resolve(strict=True)
    source = run / "code"
    cache = run / "cache"
    device_ids = [int(device) for device in options.gpus.split(",")]
    status_file = run / "suite_status.json"
    env_cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2")
    env_gpu = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2")
    selected = {}
    smoke_verified = False

    def status(phase, **extra):
        doc = dict(observed=timestamp(), phase=phase, groups=list(GROUPS), completed=selected,
                   cpu_smoke_passed=smoke_verified, **extra)
        atomic_json(status_file, doc)
        print(json.dumps(doc), flush=True)

    def train_args(out, group, device, microbatch):
        return [sys.executable, "-B", "-u", str(source / "train.py"), "--cache", str(cache),
                "--out", str(out), "--group", group, "--device", device,
                "--microbatch", str(microbatch), "--imagenet-weights", str(options.weights)]

    def wait_gpu(min_free_mib, group):
        while True:
            all_gpus = gpu_memory()
            available = {idx: all_gpus[idx] for idx in device_ids}
            usable = [idx for idx in device_ids if available[idx]["free_mib"] >= min_free_mib]
            if usable:
                return max(usable, key=lambda idx: available[idx]["free_mib"])
            status("waiting_for_gpu", next_group=group, gpu=available, required_free_mib=min_free_mib)
            time.sleep(45)

    try:
        status("building_cache")
        while not cache.is_dir() and owned_cache_builder(run):
            time.sleep(10)
        if not cache.is_dir():
            run_logged([sys.executable, "-B", "-u", str(source / "data.py"), "build", str(options.dataset), str(cache)],
                       run / "cache_build.log", env_cpu)
        status("verifying_indices")
        run_logged([sys.executable, "-B", "-u", str(source / "data.py"), "verify", str(options.dataset), str(cache)],
                   run / "cache_verify.log", env_cpu)
        metadata = json.loads((cache / "metadata.json").read_bytes())
        receipt = {key: metadata[key] for key in ("dataset_manifest_sha256", "sampling_manifest_sha256", "frames",
                                                   "splits", "index_sha256") if key in metadata}
        atomic_json(run / "preflight.json", dict(observed=timestamp(), index_verified=True, **receipt))

        status("smoking_cpu")
        smoke_cpu = run / "smoke_cpu"
        run_logged(train_args(smoke_cpu, "clean", "cpu", 2) + ["--smoke"], run / "smoke_cpu.log", env_cpu)
        smoke_verified = True
        status("freezing_holdout_design")
        eval_args = [sys.executable, "-B", "-u", str(source / "evaluate.py"), "--cache", str(cache),
                     "--dataset", str(options.dataset), "--out", str(run)]
        run_logged(eval_args + ["--device", "cpu", "--design-only", "--sheet", str(run / "private_i1_eval_pairs.jpg")],
                   run / "eval_design.log", env_cpu)
        gpu = wait_gpu(options.min_free_mib, "all_groups_smoke")
        status("smoking_gpu", gpu=gpu)
        smoke_gpu = run / "smoke_gpu"
        run_logged(train_args(smoke_gpu, "clean", "cuda", options.microbatch) + ["--smoke"],
                   run / "smoke_gpu.log", dict(env_gpu, CUDA_VISIBLE_DEVICES=str(gpu)))

        for group in GROUPS:
            gpu = wait_gpu(options.min_free_mib, group)
            status("training", running=group, gpu=gpu)
            out = run / group
            run_logged(train_args(out, group, "cuda", options.microbatch), run / f"{group}.log",
                       dict(env_gpu, CUDA_VISIBLE_DEVICES=str(gpu)))
            selected[group] = json.loads((out / "status.json").read_bytes())
        gpu = wait_gpu(min(6000, options.min_free_mib), "evaluation")
        status("evaluating", gpu=gpu)
        run_logged(eval_args + ["--device", "cuda", "--checkpoint-name", "ema_050.pt"],
                   run / "evaluate.log", dict(env_gpu, CUDA_VISIBLE_DEVICES=str(gpu)))
        status("complete")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--min-free-mib", type=int, default=14000)
    parser.add_argument("--microbatch", type=int, default=8)
    run_suite(parser.parse_args())
