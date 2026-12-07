"""Local data plots for the 18:41 review. No demonstration images."""

import runpy, io, contextlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

with contextlib.redirect_stdout(io.StringIO()):
    a = runpy.run_path(str(Path(__file__).with_name("analyze.py")))
D = a["d"]
keys = ["clean", "noise", "zero"]
colors = ["#1964B9", "#008567", "#D6532F"]
ink = "#152E44"
muted = "#506678"
grid = "#DFE7EC"
fontdir = Path("C:/Windows/Fonts")


def txt(x, y, v, s=22, c=ink, b=False, an="lm"):
    font = ImageFont.truetype(str(fontdir / ("msyhbd.ttc" if b else "msyh.ttc")), s)
    dr.text((x, y), str(v), font=font, fill=c, anchor=an)


def init(h, title, sub):
    global dr, img
    img = Image.new("RGB", (1560, h), "white")
    dr = ImageDraw.Draw(img)
    txt(68, 55, title, 38, ink, True)
    txt(68, 110, sub, 22, muted)
    for i, name in enumerate(["干净组", "加噪组", "置零组"]):
        x = 68 + 185 * i
        dr.line((x, 163, x + 42, 163), fill=colors[i], width=6)
        txt(x + 54, 163, name, 23, ink, True)


def plot(left, top, w, h, title, series, ticks, cols, ref=None):
    txt(left - 12, top - 43, title, 24, ink, True)
    lo, hi = ticks[0], ticks[-1]
    X = lambda j: left + w * (j - 40) / 46
    Y = lambda y: top + h * (hi - y) / (hi - lo)
    dr.rectangle((X(50), top, X(60), top + h), fill="#FFF4DD")
    for t in ticks:
        dr.line(
            (left, Y(t), left + w, Y(t)), fill="#97ACBD" if t == 0 else grid, width=2 if t == 0 else 1
        )
        txt(left - 14, Y(t), f"{t:g}", 18, muted, an="rm")
    for v in (40, 50, 60, 70, 80, 86):
        dr.line((X(v), top, X(v), top + h), fill=grid, width=1)
        txt(X(v), top + h + 23, v, 18, muted, an="mm")
    if ref is not None:
        for x in range(left, left + w, 18):
            dr.line((x, Y(ref), x + 9, Y(ref)), fill="#728C9F", width=2)
    for z, c in zip(series, cols):
        dr.line([(X(j + 40), Y(float(y))) for j, y in enumerate(z)], fill=c, width=4, joint="curve")
        for j in (50, 60, 70, 80):
            x, y = X(j), Y(z[j - 40])
            dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=c)


def save(name):
    img.save(name + ".png")


init(
    1100,
    "I1   /   18:41  木块偏移与三组纠偏方向",
    "横轴为执行图像序号。浅黄色标出第 50–60 帧，木块影像从夹口中央移向左指。",
)
wood = np.array(
    [
        D["wood"][str(i)]["visible_wood_center_px"][0] - np.mean(D["wood"][str(i)]["finger_edges_px"])
        for i in range(40, 87)
    ]
)
plot(
    112,
    255,
    1354,
    221,
    "腕部图像中木块相对夹口中心的横向偏差  /  px     负值表示偏左",
    [wood],
    [-60, -50, -40, -30, -20, -10, 0, 10],
    ["#394C61"],
)
sets = {k: np.asarray(D["groups"][k]["at_image"]) for k in keys}
shifts = [a["proj"](sets[k][:, -1], a["sent"][a["sync"][40:]], a["left"][40:]) for k in keys]
plot(
    112,
    600,
    1354,
    310,
    "八步预测末端相对拍照时已发目标的横向位移  /  mm     正值表示向左纠偏",
    shifts,
    [-36, -30, -24, -18, -12, -6, 0, 6],
    colors,
)
txt(
    68, 990, "第 70–86 帧，加噪组连续 17 帧预测向左。干净组和置零组在这一段均未持续回正。", 24, ink, True
)
txt(
    68,
    1044,
    "每帧独立回放，不能累加。位移由历史腕部方向拟合与名义运动学估算，后段木块部分被遮挡。",
    21,
    muted,
)
save("direction")
init(
    1310,
    "I1   /   18:41  六轴预测轨迹",
    "三组共用实测图像与反馈。曲线表示各帧重算后，第 8 步相对拍照当时上一实发目标的角度变化。",
)
txt(1432, 162, "纵轴为角度变化（°）    横轴为图像序号", 20, muted, an="rm")
for i in range(6):
    data = [np.rad2deg(sets[k][:, -1, i] - a["sent"][a["sync"][40:], i]) for k in keys]
    m = max(abs(np.array(data).min()), np.array(data).max())
    lim = next(v for v in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16] if v >= m)
    plot(
        110 + 742 * (i % 2),
        260 + 340 * (i // 2),
        613,
        211,
        "J" + str(i + 1),
        data,
        np.linspace(-lim, lim, 5),
        colors,
    )
txt(68, 1251, "各轴采用独立量程。关节角度的正负不能直接代表夹口左右方向，需将六轴一起换算。", 21, muted)
save("six_axes")
