"""Trace the selected gripper dimension in archived pure ODE field runs."""
import json
import sys
from pathlib import Path


def read_rows(path):
    with path.open("rb") as src:
        for line in src:
            yield json.loads(line)


def audit(folder, start):
    log, = folder.glob("20261202_" + start + "*pure-ode74*.jsonl")
    session = log.with_suffix("")
    inputs = {r["stamp"]: r for r in read_rows(session / "inputs.jsonl") if r["mode_at_query"] == "execute"}
    sent = {r["stamp"]: r for r in read_rows(log) if "ode_raw_target" in r and "sent" in r}
    goals = []
    feedback = []
    stop = None
    for r in read_rows(session / "pika.jsonl"):
        if r["event"] == "pika_target_write_end" and r["outcome"] == "sent":
            goals.append(r)
        elif r["event"] == "pika_usb_read":
            feedback.extend((f["rx_ns"], f["width_mm"]) for f in r["frames"] if f["width_mm"] is not None)
        elif r["event"] == "stop_requested":
            stop = r["mono_ns"]
    assert len(sent) == len(goals) and {g["prediction_ns"] for g in goals} == set(sent)
    predicted = [r["p"][6] for r in inputs.values()]
    widths = []
    deltas = []
    for goal in goals:
        stamp = goal["prediction_ns"]
        r = sent[stamp]
        assert inputs[stamp]["p"] == r["ode_raw_target"] == r["p"]
        assert r["sent"][6] == r["pika_target_mm"] == goal["goal_mm"]
        raw = r["ode_raw_target"][6]
        delta = r["sent"][6] - raw
        assert abs(delta-r["actuator_limit_delta"][6]) < 1e-8
        widths.append(raw)
        deltas.append(abs(delta))
    last_rx, last_width = max((t, w) for t, w in feedback if t < stop)
    return dict(run=session.name, execute_candidates=len(predicted), writes=len(goals),
                candidate_range_mm=[min(predicted), max(predicted)],
                candidates_at_or_below_55=sum(x <= 55 for x in predicted),
                last_eight_raw_mm=[round(x, 4) for x in widths[-8:]],
                last_unwritten_mm=[round(inputs[k]["p"][6], 4) for k in sorted(set(inputs)-set(sent))],
                max_raw_to_sent_difference_mm=max(deltas), changed_goals=sum(x>1e-8 for x in deltas),
                feedback_before_stop_mm=round(last_width, 4),
                feedback_before_stop_age_ms=round((stop-last_rx)/1e6, 3))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(json.dumps([audit(folder, start) for start in ("215921","223609","224036","224134","231307")],
                     indent=2, allow_nan=False))
