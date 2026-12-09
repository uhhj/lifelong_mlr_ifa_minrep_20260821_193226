"""Set up the clean-feedback B1 run from the frozen D25 source and cache."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys


BASELINE = "b1_d_train50_20261209"
RUN = "b1_d_train50_state_20261209"
TRAINER = "dc5268d454392798e84d37ce6185f21eb9e339d778cc562d297532c30f6ba74d"
SCORER = "15c4eb7aeb56ad870982a01448b47eda490b580c9c36e8cce42af6b1c19b1304"


def digest(path):
    with path.open("rb") as stream:
        return stream_hash(stream)


def stream_hash(stream):
    h = sha256()
    for data in iter(lambda: stream.read(4 << 20), b""):
        h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


def replace_exact(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def setup(project):
    runs = project / "offline_diagnostics"
    old, run = runs / BASELINE, runs / RUN
    assert digest(old/"code/b1train.py") == TRAINER
    assert digest(old/"code/b1eval.py") == SCORER
    cache = old / "cache"
    split = read(cache / "selection.json")["splits"]
    groups = ("密集摆位", "多摆位", "纠偏")
    for name, expected in (("train", (20,17,13)), ("val", (3,3,2)), ("test", (3,3,2))):
        counts = Counter(r["group"] for r in split[name])
        assert tuple(counts[g] for g in groups) == expected
        assert len(split[name]) == sum(expected)
    if run.exists():
        raise FileExistsError(run)

    trainer = (old/"code/b1train.py").read_text(encoding="utf8")
    trainer = replace_exact(trainer, "B1 image-only relative-tool ODE", "B1 clean-feedback relative-tool ODE")
    # The original C path already implements normalized q7, relative labels and zero ODE start.
    trainer = replace_exact(trainer, '"D"', '"C"', 13)
    trainer = replace_exact(trainer, 'group="C", task="B1", budget=', 'group="C", task="B1", observation="clean normalized measured q7", budget=')
    trainer = replace_exact(trainer,
        "            return model(images,hist,obs,anchor).float()",
        "            torch.testing.assert_close(obs, model.state_normalized(q))\n"
        "            assert torch.count_nonzero(anchor) == 0\n"
        "            return model(images,hist,obs,anchor).float()")
    trainer = replace_exact(trainer,
        "        feedback_change=float((native-probe(q+.3,prev)).abs().max())\n"
        "        prior_change=float((native-probe(q,prev+.3)).abs().max())\n"
        "        assert feedback_change==prior_change==0.",
        "        moved_joints=q.clone(); moved_joints[:,:6]+=.15\n"
        "        moved_jaw=q.clone(); moved_jaw[:,6]+=10.\n"
        "        joints_change=float((native-probe(moved_joints,prev)).abs().max())\n"
        "        jaw_change=float((native-probe(moved_jaw,prev)).abs().max())\n"
        "        prior_change=float((native-probe(q,prev+.3)).abs().max())\n"
        "        assert joints_change>0. and jaw_change>0. and prior_change==0.")
    trainer = replace_exact(trainer, 'feedback_max_change=feedback_change, prior_max_change=prior_change,',
                            'joints_max_change=joints_change, gripper_max_change=jaw_change, prior_max_change=prior_change,')
    scorer = replace_exact((old/"code/b1eval.py").read_text(encoding="utf8"), "'D'", "'C'", 4)
    compile(trainer,"b1train.py","exec")
    compile(scorer,"b1eval.py","exec")
    (run/"code").mkdir(parents=True)
    (run/"cache").symlink_to(cache, target_is_directory=True)
    (run/"code/b1train.py").write_text(trainer, encoding="utf8")
    (run/"code/b1eval.py").write_text(scorer, encoding="utf8")
    shutil.copyfile(Path(__file__),run/"code/prepare_state.py")
    protected = []
    for name in (BASELINE,"b1_d_train50_mix3578_20261209"):
        folder=runs/name
        lock=read(folder/"evaluation/selection.json")
        path=folder/"D"/f"ema_{lock['epoch']:03d}.pt"
        for file, expected in ((path,lock["weight"]), (folder/"evaluation/selection.json",None), (folder/"evaluation/test_results.json",None)):
            h=digest(file)
            assert expected is None or h==expected
            protected.append({"file":file.relative_to(project).as_posix(),"sha256":h})
    camera=project/"agilex_data_tools/piper_test_console_pika_b1_full_v1/wrist_camera.json"
    write(run/"source_identity.json",dict(
        reference=BASELINE, selected_baseline_sha256=read(old/"evaluation/selection.json")["weight"],
        split_counts={s:len(rows) for s,rows in split.items()}, train_per_group=dict(Counter(r["group"] for r in split["train"])),
        cache_manifest_sha256=digest(cache/"preflight.json"), split_manifest_sha256=digest(cache/"selection.json"),
        evaluation_camera_sha256=digest(camera), protected=protected,
        code={n:{"original":digest(old/"code"/n),"state_variant":digest(run/"code"/n)} for n in ("b1train.py","b1eval.py")}))
    return run


if __name__ == "__main__":
    print(setup(Path(sys.argv[1])).name)
