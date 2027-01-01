"""図を描く小さな道具（Pillow だけで描く。matplotlib がない環境でも動くように）。

棒グラフ（個体ごとの値を点で重ねる）と折れ線グラフの2種類だけ。
色は色覚の違いがあっても見分けやすい Okabe-Ito の配色。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999"]
FONT_PATHS = ["/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
              "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
              "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc",
              "C:/Windows/Fonts/meiryo.ttc"]


def font(size: int):
    for p in FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


class Canvas:
    def __init__(self, w: int, h: int, title: str = ""):
        self.img = Image.new("RGB", (w, h), "white")
        self.d = ImageDraw.Draw(self.img)
        self.w, self.h = w, h
        if title:
            self.d.text((24, 16), title, fill="black", font=font(26))

    def save(self, path):
        self.img.save(path)


def bars(cv: Canvas, box, groups, series: dict, ylabel: str = "", ymax: float | None = None,
         pct: bool = True, subtitle: str = "", chance: float | None = None, chance_label: str = "偶然"):
    """groups: x 軸の名前。series: {系列名: [グループごとの値のリスト（個体ごと）]}。"""
    x0, y0, x1, y1 = box
    d = cv.d
    f, fs = font(17), font(15)
    if subtitle:
        d.text((x0, y0 - 30), subtitle, fill="black", font=font(20))
    left, bottom = x0 + 60, y1 - 50
    top = y0 + 10
    allv = [v for s in series.values() for g in s for v in (g if isinstance(g, (list, tuple)) else [g])]
    vmax = ymax or (max(allv) * 1.15 if allv else 1)
    def Y(v):
        return bottom - (bottom - top) * (v / vmax)
    step = next((s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 50) if vmax / s <= 7), vmax / 5)
    k = 0
    while k * step <= vmax + 1e-9:
        v = k * step
        y = Y(v)
        d.line([(left, y), (x1, y)], fill=(230, 230, 230), width=1)
        lab = f"{v:.0%}" if pct else f"{v:g}"
        d.text((left - 8, y), lab, fill=(90, 90, 90), font=fs, anchor="rm")
        k += 1
    d.line([(left, top), (left, bottom), (x1, bottom)], fill="black", width=2)
    if ylabel:
        d.text((x0, top - 2), ylabel, fill=(60, 60, 60), font=fs)
    ng, ns = len(groups), len(series)
    gw = (x1 - left) / ng
    bw = gw * 0.75 / ns
    for gi, g in enumerate(groups):
        cx = left + gw * gi + gw * 0.125
        for si, (name, vals) in enumerate(series.items()):
            v = vals[gi]
            v = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
            m = float(np.mean(v)) if v else 0.0
            bx = cx + si * bw
            col = _hex(COLORS[si % len(COLORS)])
            d.rectangle([bx + 2, Y(m), bx + bw - 2, bottom], fill=col)
            for j, vv in enumerate(v):
                px = bx + bw / 2 + (j - (len(v) - 1) / 2) * 6
                d.ellipse([px - 3, Y(vv) - 3, px + 3, Y(vv) + 3], fill="white", outline="black")
            lab = f"{m:.0%}" if pct else f"{m:.2g}"
            d.text((bx + bw / 2, min(Y(m), min(Y(vv) for vv in v)) - 7), lab, fill="black", font=fs, anchor="mb")
        d.text((left + gw * gi + gw / 2, bottom + 8), g, fill="black", font=f, anchor="ma")
    if chance is not None:
        y = Y(chance)
        for xx in range(int(left), int(x1), 12):
            d.line([(xx, y), (xx + 6, y)], fill=(200, 0, 0), width=2)
        d.text((x1 - 4, y - 4), chance_label, fill=(200, 0, 0), font=fs, anchor="rb")
    # 凡例
    lx = left
    for si, name in enumerate(series):
        col = _hex(COLORS[si % len(COLORS)])
        d.rectangle([lx, y1 - 18, lx + 14, y1 - 4], fill=col)
        d.text((lx + 20, y1 - 11), name, fill="black", font=fs, anchor="lm")
        lx += 30 + d.textlength(name, font=fs)


def lines(cv: Canvas, box, xs, series: dict, ylabel: str = "", ymax: float = 1.0, subtitle: str = "",
          marks: list | None = None, xlabel: str = "", step: bool = False):
    x0, y0, x1, y1 = box
    d = cv.d
    fs = font(15)
    if subtitle:
        d.text((x0, y0 - 30), subtitle, fill="black", font=font(20))
    left, bottom, top = x0 + 60, y1 - 50, y0 + 10
    xmin, xmax = float(min(xs)), float(max(xs))
    def X(v):
        return left + (x1 - left) * (v - xmin) / max(xmax - xmin, 1e-9)
    def Y(v):
        return bottom - (bottom - top) * (v / ymax)
    for k in range(6):
        v = ymax * k / 5
        d.line([(left, Y(v)), (x1, Y(v))], fill=(230, 230, 230))
        d.text((left - 8, Y(v)), f"{v:.1f}", fill=(90, 90, 90), font=fs, anchor="rm")
    d.line([(left, top), (left, bottom), (x1, bottom)], fill="black", width=2)
    for k in range(6):
        v = xmin + (xmax - xmin) * k / 5
        d.text((X(v), bottom + 6), f"{v:.0f}", fill=(90, 90, 90), font=fs, anchor="ma")
    if xlabel:
        d.text((x1, bottom + 26), xlabel, fill=(60, 60, 60), font=fs, anchor="ra")
    if ylabel:
        d.text((x0, top - 2), ylabel, fill=(60, 60, 60), font=fs)
    for si, (name, ys) in enumerate(series.items()):
        col = _hex(COLORS[si % len(COLORS)])
        pts = [(X(x), Y(y)) for x, y in zip(xs, ys)]
        if step:
            for (px, py), x in zip(pts, xs):
                if py < bottom - 0.5:
                    d.rectangle([px - 2, py, px + 2, bottom], fill=col)
        else:
            d.line(pts, fill=col, width=3)
    for (x, lab) in (marks or []):
        d.line([(X(x), top), (X(x), bottom)], fill=(120, 120, 120), width=1)
        d.text((X(x) + 3, top + 2), lab, fill=(80, 80, 80), font=fs)
    lx = left
    for si, name in enumerate(series):
        col = _hex(COLORS[si % len(COLORS)])
        d.rectangle([lx, y1 - 18, lx + 14, y1 - 4], fill=col)
        d.text((lx + 20, y1 - 11), name, fill="black", font=fs, anchor="lm")
        lx += 30 + d.textlength(name, font=fs)
