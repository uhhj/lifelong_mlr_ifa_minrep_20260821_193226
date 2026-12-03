"""Replay the native-ROI candidate against the frozen 70 archival observations."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scene_pair(folder, row):
    scene = cv2.imread(str(folder / row["images"]["scene"]))
    cache = cv2.imread(str(folder / row["images"]["model"]))
    if scene is None or scene.shape != (480, 1280, 3) or cache is None or cache.shape != (128, 256, 3):
        raise ValueError("Expected paired 640x480 scene JPEG and paired 128x128 input PNG")
    assert row["images"]["scene"].endswith(".jpg") and row["images"]["model"].endswith(".png")
    overhead = scene[:, :640]
    # This JPEG was written from the same pair as the lossless model input.
    # Quantify recompression with the historical whole-frame transform.
    padded = cv2.copyMakeBorder(overhead, 80, 80, 0, 0, cv2.BORDER_CONSTANT)
    historic = cv2.resize(padded, (128, 128), interpolation=cv2.INTER_AREA)
    diff = np.abs(historic.astype(np.int16) - cache[:, :128].astype(np.int16))
    return overhead, cv2.cvtColor(cache[:, 128:], cv2.COLOR_BGR2RGB), float(diff.mean())


def build_observation(folder, entries, row, pixels, convert):
    stamps = row["history"]
    assert len(stamps) == 8 and stamps[-1] == row["stamp"] and all(a < b for a,b in zip(stamps, stamps[1:]))
    for stamp in stamps:
        if stamp not in pixels:
            overhead, wrist, jpeg_error = scene_pair(folder, entries[stamp])
            chw = convert(overhead)
            assert chw.dtype == np.uint8 and chw.shape == (3,192,288)
            pixels[stamp] = (chw.transpose(1,2,0), wrist, jpeg_error)
    def batch(i):
        x = torch.from_numpy(np.stack([pixels[s][i] for s in stamps]))
        return x.permute(0,3,1,2).contiguous().unsqueeze(0).cuda().float().div_(255)
    return dict(overhead=batch(0), wrist=batch(1),
                agent_pos=torch.tensor([entries[s]["q"] for s in stamps], dtype=torch.float32, device="cuda")[None])


def source_rows(folder, old):
    rows = old.lines(folder/"inputs.jsonl")
    entries = {r["stamp"]: r for r in rows}
    execute = [r for r in rows if r["mode_at_query"] == "execute"]
    chunks = [r for r in execute if r["plan"]["chunk_stamp"] == r["stamp"]]
    assert len(entries) == len(rows) and all(r["plan"]["ready"] for r in execute)
    assert {r["plan"]["chunk_stamp"] for r in execute} == {r["stamp"] for r in chunks}
    return entries, chunks


@torch.inference_mode()
def evaluate(args):
    old = module(args.previous_replay, "frozen_field_tools")
    ref = read(args.poses)
    matched = read(args.matches)
    prior = read(args.prior_private)
    published = read(args.prior_aggregate)
    endpoint = read(args.geometry_evidence)
    assert old.sha(args.previous_replay) == args.expected_previous_code_hash
    assert old.sha(args.prior_aggregate) == "6c5a5be90b1bfe8cb49a3abdb1ac18aa1706ed4a732c7d421d34407390764a90"
    sys.path.insert(0, str(args.work/"offline_diagnostics/b1_ode_lerobot_20261123/code/reference"))
    sys.path.insert(0, str(args.candidate))
    prep = module(args.preprocess, "frozen_native_input")
    convert = getattr(prep, args.convert_fn)
    model, identity = old.model_for(args.candidate, "native_imagenet")
    weak = published["identity"]["reduced"]
    assert identity["manifest"] == weak["manifest"] and identity["normalizer"] == weak["normalizer"]
    fk = old.pose_reader(args.work, endpoint)
    station = args.work/"piper_test_console_pika_b1_full_v1"
    projection = np.asarray(read(station/"b1_coupled_calibration.json")["overhead_matrix"])
    unit = np.asarray(endpoint["base_xy_radial_unit"])
    samples = [r["radial_mm"] for r in ref["expert"] if r["uv"] is not None]
    center = np.median(samples)
    bounds = [min(samples)-center, max(samples)-center]
    assert np.allclose(bounds, published["reference_radial_centered_range_mm"])
    orientation = {r["id"]:np.asarray(r["R"]) for r in ref["expert"]}
    result = dict(identity=identity, previous_models={k:published["identity"][k]["checkpoint"]
                  for k in ("deployed_and_training_control","reduced")}, field_geometry_sha=old.sha(args.geometry_evidence),
                  previous_paired_metrics_sha=old.sha(args.prior_private), convert_source_sha=old.sha(args.preprocess),
                  input_source="native overhead scene JPEG, wrist lossless original model PNG", runs={})
    for key, field in ref["field"].items():
        folder, = [p for p in (args.work/"policy_runs").glob("20261202_"+key+"*_B1-pure-ode74-*") if p.is_dir()]
        entries, chunks = source_rows(folder, old)
        packets = matched[key]["matching"]["before_joint_and_image"]
        assert [s["seq"] for s in field] == prior[key]["sequences"] == [p["seq"] for p in packets]
        assert all(np.allclose(s["uv"],field[0]["uv"]) for s in field)
        origin = (np.r_[field[0]["uv"], 1] @ projection) @ unit + center
        def measure(q, row):
            tcp, R = fk(q)
            radial = float(tcp[:2] @ unit - origin)
            angle = float(old.twist(R, orientation[row["nearest_orientation_expert_id"]]))
            return dict(radial_mm=radial, twist_deg=angle, absolute_radial_mm=abs(radial), absolute_twist_deg=abs(angle))
        cache = {}
        def obs(row):
            return build_observation(folder, entries, row, cache, convert)
        def anchor(row):
            return torch.tensor(row["plan"]["previous_sent"], device="cuda", dtype=torch.float32)[None]
        torch.manual_seed(42)
        paths = {}
        for row in chunks:
            paths[row["stamp"]] = model.predict_action(obs(row), a0=anchor(row), eps_center=True)["action"][0].cpu().numpy()
            assert paths[row["stamp"]].shape == (8, 7)
        views = {}
        for view in ("past_sent_step","same_observation_step","fresh_eighth_zero_eps"):
            native = []
            for field_row, packet in zip(field, packets):
                source = entries[packet["source_stamp"]]
                assert source["cameras"]["wrist"]["sequence"] == field_row["seq"]
                if view == "fresh_eighth_zero_eps":
                    a0 = anchor(source)
                    q = model.predict_action(obs(source), a0=a0, eps=torch.zeros_like(a0))["action"][0,7].cpu().numpy()
                else:
                    plan = (entries[packet["packet_stamp"]] if view == "past_sent_step" else source)["plan"]
                    if view == "past_sent_step":
                        assert plan["chunk_stamp"] == packet["chunk_stamp"] and plan["offset"] == packet["offset"]
                    q = paths[plan["chunk_stamp"]][plan["offset"]]
                native.append(measure(q,field_row))
            models = {name:prior[key]["models"][name][view] for name in ("deployed","reduced")}
            for name, rows in models.items():
                assert old.describe(rows)["radial_mm"] == published["runs"][key]["metrics"][view][name]["radial_mm"]
            models["native_imagenet"] = native
            views[view] = {}
            for name, rows in models.items():
                views[view][name] = dict(radial_mm=old.stats([r["radial_mm"] for r in rows]),
                                         twist_deg=old.stats([r["twist_deg"] for r in rows]),
                                         within_radial_range=sum(bool(bounds[0]<=r["radial_mm"]<=bounds[1]) for r in rows))
            views[view]["vs_reduced"] = old.compare(models["reduced"], native)
            views[view]["vs_deployed"] = old.compare(models["deployed"], native)
        result["runs"][key] = dict(count=len(field), replayed_chunk_count=len(paths), paired=views,
                                    unique_source_images=len(cache),
                                    jpeg_downsample_mean_absolute_pixel_error=old.stats([r[2] for r in cache.values()]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("work","candidate","preprocess","previous_replay","poses","matches","prior_private","prior_aggregate","geometry_evidence"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--convert-fn", default="overhead_chw", help="Training cache conversion, native BGR to CHW RGB uint8")
    parser.add_argument("--expected-previous-code-hash", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args), indent=2, allow_nan=False, sort_keys=True))
