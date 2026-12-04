"""Produce compact start-pose audit outputs from starts.py's private results."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def export(source, output, individual):
    audit = json.loads(source.read_bytes())
    groups, rows = audit["cohorts"], audit["episodes"]
    ranked = sorted(rows, key=lambda r: r["center_distance_mm"])
    ranks = {row["id"]: i + 1 for i, row in enumerate(ranked)}
    with individual.open("w", encoding="utf-8") as table:
        table.write("# 74 条 B1 示范的首帧与收爪位移\n\n")
        table.write("按木块到 (247,342) 的标定平面距离排序。六轴单位为度，坐标和位移单位为 mm。净横移保留方向，累计横移累计逐帧绝对变化。\n\n")
        table.write("|近邻序号|示范|J1, J2, J3, J4, J5, J6|夹口 X, Y, Z|净横移|累计横移|\n|---:|---|---|---|---:|---:|\n")
        for row in ranked:
            joints = ", ".join(f"{x:.2f}" for x in row["q0"])
            xyz = ", ".join(f"{x:.2f}" for x in row["xyz0"])
            table.write(f"|{ranks[row['id']]}|{row['id']}|{joints}|{xyz}|{row['signed_lateral_mm']:+.2f}|{row['travel_lateral_mm']:.2f}|\n")
    summary = {k: v for k, v in audit.items() if k != "episodes"}
    summary["private_result_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    summary["episode_lateral_movement_mm"] = [
        dict(id=r["id"], center_rank=ranks[r["id"]], signed=round(r["signed_lateral_mm"], 3),
             cumulative=round(r["travel_lateral_mm"], 3)) for r in rows]
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5), constrained_layout=True)
    for prefix, label, color, marker in (("20261123", "Nov 23", "#216984", "o"), ("20261202", "Dec 2", "#bf622e", "^")):
        points = np.array([r["xyz0"][:2] for r in rows if r["id"].startswith(prefix)])
        left.scatter(*points.T, c=color, marker=marker, s=28, label=label)
    local = np.array([row["xyz0"][:2] for row in ranked[:14]])
    left.scatter(*local.T, facecolors="none", edgecolors="#222222", s=110, linewidths=1, label="Nearest 14 block placements")
    left.scatter(*audit["trial_first_xyz"][:2], marker="*", c="#8b184c", s=150, label="Dec 4 trial")
    left.set(xlabel="Start TCP, base X (mm)", ylabel="Start TCP, base Y (mm)", title="Start positions")
    left.set_aspect("equal", adjustable="datalim")
    left.legend(fontsize=8)
    cohorts = [rows, [r for r in rows if r["id"].startswith("20261123")],
               [r for r in rows if r["id"].startswith("20261202")], ranked[:10], ranked[:14]]
    names = ["All 74", "Nov 23", "Dec 2", "Nearest 10", "Nearest 14"]
    right.boxplot([[r["signed_lateral_mm"] for r in c] for c in cohorts])
    right.set_xticks(range(1, 6), names, rotation=22)
    right.axhline(0, color="#666666", linewidth=.8, linestyle="--")
    right.set(ylabel="Signed lateral displacement (mm)", title="First feedback to close command")
    for ax in (left, right):
        ax.grid(alpha=.18)
    fig.savefig(output / "start_positions.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for argument in ["private_result", "public_directory", "private_table"]:
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    export(args.private_result, args.public_directory, args.private_table)
