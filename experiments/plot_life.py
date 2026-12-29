"""life_days.py の日ごとの変化を1枚の図にまとめる。

    python experiments/plot_life.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for f in ("Noto Sans CJK JP", "Hiragino Sans", "IPAexGothic", "IPAPGothic", "IPAGothic", "Yu Gothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

COL = {"life": "#c76a1c", "nolife": "#7a7a7a"}
LAB = {"life": "生活あり", "nolife": "生活なし"}
PANELS = [
    ("文らしさ（助詞・接続語入り）", lambda m: m["grammar"]),
    ("接続語の種類の多さ（ビット）", lambda m: m["conn_entropy"]),
    ("返事で「わかってもらえた」度合い", lambda m: m["understood"]),
    ("返事の噛み合い（偶然との差）", lambda m: m["mesh"] - m["mesh_chance"]),
    ("言葉の意味の一致（4体の平均）", lambda m: m["agree"]),
    ("気持ちの言葉と本当の機嫌の一致（＋なら一致）\n（明るい言葉のときの機嫌 − 暗い言葉のとき）", lambda m: m["emotion_gap"]),
]


def smooth(y, k=5):
    y = np.array(y, dtype=float)
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        w = y[max(0, i - k + 1): i + 1]
        w = w[~np.isnan(w)]
        if len(w):
            out[i] = w.mean()
    return out


def main() -> None:
    runs = {}
    for p in sorted((ROOT / "results" / "life").glob("*_seed*/days.json")):
        runs[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (title, fn) in zip(axes.flat, PANELS):
        for name, days in runs.items():
            cond = name.split("_")[0]
            x = [m["day"] for m in days]
            y = [fn(m) if fn(m) is not None else np.nan for m in days]
            ax.plot(x, y, color=COL[cond], alpha=0.25, lw=1)
            ax.plot(x, smooth(y), color=COL[cond], lw=2,
                    label=f"{LAB[cond]}（{int(name.split('seed')[1]) + 1}組目）",
                    ls="-" if name.endswith("0") else "--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("日")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle("人間に近い生活を続けたときの日ごとの変化（太線は5日の移動平均）", fontsize=13)
    fig.tight_layout()
    out = ROOT / "results" / "life_summary.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
