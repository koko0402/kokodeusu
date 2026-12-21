"""h11_16.py の結果を1枚の図にまとめる。各仮説ごとに「全部あり」と「その仕組みだけ外した」を並べる。

    python experiments/plot_h11_16.py
"""

from __future__ import annotations

import json
from collections import defaultdict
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

PANELS = [
    ("no1", "H11 2つの考えを接続語でつなぐ", "接続語が入ったひと言の割合", lambda r: r["connective_rate"]),
    ("no2", "H12 伝わった言い方を強める", "返事で「わかってもらえた」度合い", lambda r: r["understood_last"]),
    ("no3", "H13 文の型で覚える", "本にある形の節の割合", lambda r: r["frame_ok"]),
    ("no4", "H14 話し相手を選ぶ", "話し方の個性（1で差なし）", lambda r: float(np.mean(list(r["speech_index"].values())))),
    ("no5", "H15 夜に会話を思い返す", "言葉の意味の一致（4体の平均）", lambda r: float(np.mean(list(r["agree"].values())))),
    ("no6", "H16 機嫌で話題が変わる", "機嫌と話題の好き嫌いの相関", lambda r: float(np.mean(list(r["mood_read"].values()))) if r["mood_read"] else np.nan),
]
FULL_C, OFF_C = "#c76a1c", "#9a9a9a"


def main() -> None:
    res: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((ROOT / "results" / "h11_16").glob("*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res[d["cond"]].append(d)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (off, title, ylabel, fn) in zip(axes.flat, PANELS):
        for i, (c, lab, col) in enumerate([("full", "全部あり", FULL_C), (off, "これだけ外す", OFF_C)]):
            v = np.array([fn(r) for r in res.get(c, [])], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue
            ax.bar(i, v.mean(), color=col, width=0.6, alpha=0.85)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color="#222", s=18, zorder=3)
            ax.text(i, v.mean(), f"{v.mean():.2f}", ha="center", va="bottom", fontsize=11)
        ax.set_xticks([0, 1], ["全部あり", "これだけ外す"])
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("H11〜H16：仕組みを1つずつ外したときの違い（4体×3組×250ターン、点は1組ずつ）", fontsize=13)
    fig.tight_layout()
    out = ROOT / "results" / "h11_16_summary.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
