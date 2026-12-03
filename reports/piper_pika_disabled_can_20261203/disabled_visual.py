"""Summarize already paired camera-only edge estimates and manual-window records."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys


def review(folder):
    rows = json.loads((folder / "wrist_edges.json").read_bytes())
    groups, active = [], []
    for row in sorted(rows, key=lambda r: (r["run"], r["t"])):
        if active and (row["status"] != 0 or row["run"] != active[-1]["run"] or row["t"] - active[-1]["t"] > 100_000_000):
            groups.append(active)
            active = []
        if row["status"] == 0:
            active.append(row)
    if active:
        groups.append(active)
    summary = []
    for group in groups:
        gaps = [row["gap"] for row in group if row["gap"] is not None]
        q = [row["q"] for row in group]
        summary.append(dict(n=len(q), measurable=len(gaps), minimum_px=min(gaps, default=None),
                            maximum_px=max(gaps, default=None), angle_span_rad=round(max(q)-min(q), 6)))
    windows = []
    tz = timezone(timedelta(hours=8))
    for path in sorted(folder.glob("sdk-17962994*.json")):
        run = json.loads(path.read_bytes())
        unique_values = {tuple(r[1:]) for r in run["recent_feedback"]}
        windows.append(dict(time_beijing=datetime.fromtimestamp(run["wall_ns"]/1e9, tz).isoformat(timespec="seconds"),
                            goals=len(run["goals"]), history_length=len(run["recent_feedback"]),
                            width_mm_voltage_v_status=[list(row) for row in sorted(unique_values)]))
    return dict(disabled_groups=summary, measurable_frames=sum(s["measurable"] for s in summary),
                frames=sum(s["n"] for s in summary), groups_with_multiple_measurements=sum(s["measurable"] >= 2 for s in summary),
                largest_within_group_gap_span_px=max(s["maximum_px"]-s["minimum_px"] for s in summary if s["measurable"] >= 2),
                manual_logs=windows)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), indent=2))
