"""Plot measured changes and aggregate counterfactual outcomes only."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


folder = Path(__file__).resolve().parent
source = json.loads((folder / "evidence.json").read_bytes())
font = Path("C:/Windows/Fonts/msyh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    mpl.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
else:
    mpl.rcParams["font.family"] = "Noto Sans CJK SC"
mpl.rcParams.update({"axes.unicode_minus": False, "font.size": 11})
navy = "#112d45"
slate = "#486078"
orange = "#b34d2b"
teal = "#00786d"
blue = "#3d6ca4"
grid = "#dfe6ee"
ts, target, actual, axial, side, z, angle = np.asarray(source["field"][-1]["chart"]).T
fig = plt.figure(figsize=(11.2, 8.3), facecolor="white")
fig.text(0.068, 0.938, "J35 对准把手后，末端仍向里推并转动", color=navy, size=21, weight="bold")
fig.text(
    0.068, 0.895, "B3 开抽屉    /    19:13:52 实测    /    按实际执行开始计时", color=slate, size=12
)
axes = [fig.add_axes([0.107, b, 0.82, h]) for b, h in [(0.64, 0.172), (0.367, 0.174), (0.145, 0.135)]]
for k, a in enumerate(axes):
    a.spines[:].set_visible(False)
    a.tick_params(colors=slate, length=0, pad=5)
    a.set_axisbelow(True)
    a.grid(True, axis="y", lw=0.65, color=grid)
    a.axvspan(3.134, 4.8642, facecolor="#fff3e8", zorder=-3)
    for t in [3.134, 4.8642]:
        a.axvline(t, color="#c8845f", ls="--", lw=1, zorder=-2)
    a.set_xlim(2.7, 6.38)
    a.set_xticks([3, 3.5, 4, 4.5, 5, 5.5, 6])
    if k < 2:
        a.tick_params(labelbottom=False)
    a.set_title(
        ["夹爪开度（mm）", "末端位移（mm）", "末端姿态变化（°）"][k],
        loc="left",
        fontsize=12.5,
        color=navy,
        pad=10,
    )
a, b, c = axes
a.step(ts, target, color=orange, where="post", lw=1.7, label="USB 目标")
a.plot(ts, actual, color=navy, lw=2.5, label="实测")
a.set(ylim=(23, 86), yticks=[30, 50, 70])
a.legend(
    loc="lower left",
    bbox_to_anchor=(0.68, 1.0),
    ncol=2,
    frameon=False,
    labelcolor=slate,
    borderaxespad=0,
)
a.text(3.16, 78, "3.13 s  首次收爪", color=orange, fontsize=10)
a.text(4.90, 78, "4.86 s  此后持续要求收爪", color=orange, fontsize=10)
a.text(5.55, 54, "阴影区内 7 次重新要求张开", ha="center", fontsize=10, color=orange)
b.axhline(0, color=slate, lw=0.8)
for v, col, n in [(axial, orange, "外拉方向"), (side, teal, "侧向"), (z, blue, "高度")]:
    b.plot(ts, v, color=col, lw=2.25, label=n)
    b.text(ts[-1] + 0.025, v[-1], f"{v[-1]:.1f}", color=col, va="center", size=10)
b.set(ylim=(-26, 7), yticks=[-20, -10, 0])
b.legend(
    loc="lower left",
    bbox_to_anchor=(0.53, 1.0),
    ncol=3,
    frameon=False,
    labelcolor=slate,
    borderaxespad=0,
)
c.plot(ts, angle, color=navy, lw=2.5)
c.set(ylim=(0, 22), yticks=[0, 10, 20])
c.text(ts[-1] + 0.025, angle[-1], f"{angle[-1]:.1f}°", color=navy, va="center", size=10)
c.set_xlabel("执行时间（秒）", color=slate)
fig.text(
    0.068,
    0.032,
    "位移和姿态以首次收爪为基准。外拉方向取 50 条训练示范的水平参考轴，负值表示向里。末端位移不等于抽屉位移。",
    fontsize=10,
    color=slate,
)
fig.savefig(folder / "J35.png", dpi=146)
