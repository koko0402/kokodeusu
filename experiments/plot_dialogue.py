"""dialogue.py の第2版の結果を1枚の図にまとめる（第1版は results/dialogue_v1/ に数値だけ残す）。

    python experiments/plot_dialogue.py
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

# 表示順・名前・色。第1版（外の世界なし）→ 第2版（外の世界あり）
ORDER = [
    ("solo", "ひとり", "#9a9a9a"),
    ("talk", "会話だけ", "#7fa7d6"),
    ("solo_wp", "ひとり\n＋別の経験", "#5c5c5c"),
    ("talk_ws", "会話\n＋同じ経験", "#5b8fc9"),
    ("talk_wp", "会話\n＋別の経験", "#1f4e8c"),
    ("talk_wp_v", "会話＋別の経験\n＋快不快", "#c76a1c"),
]


def load() -> dict[str, list[dict]]:
    res: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((ROOT / "results" / "dialogue_v2").glob("seed*_*.json")):
        for c, r in json.loads(p.read_text(encoding="utf-8"))["conds"].items():
            res[c].append(r)
    return res


def main() -> None:
    res = load()
    conds = [o for o in ORDER if o[0] in res]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    def bars(a, fn, title, ylabel, ref=None):
        for i, (c, _, col) in enumerate(conds):
            v = np.array([fn(r) for r in res[c]], dtype=float)
            a.bar(i, v.mean(), color=col, width=0.62)
            a.scatter(np.full(v.size, i), v, color="black", s=14, zorder=3)
        if ref is not None:
            a.axhline(ref, color="black", lw=0.8, ls="--")
        a.axvline(1.5, color="#bbbbbb", lw=1)
        a.set_xticks(x, [o[1] for o in conds], fontsize=9)
        a.set_title(title, fontsize=12, loc="left")
        a.set_ylabel(ylabel)
        a.spines[["top", "right"]].set_visible(False)

    bars(ax[0, 0], lambda r: r["cos_curve"][-1]["cos"],
         "① 2体の連想の結合の似かた", "コサイン類似度（1＝同じ脳）")
    bars(ax[0, 1], lambda r: r["speech"]["index"],
         "② 話し方の個性（2体の差 ÷ 同じ個体の中のぶれ）", "1より上＝その個体らしさ", ref=1.0)
    bars(ax[1, 0], lambda r: r["silence_last"],
         "③ 最後の1/6で黙っていた割合", "だまる割合")
    bars(ax[1, 1], lambda r: r["mesh_last"],
         "④ 会話の噛み合い（最後の1/6）", "返事が自分の話とつながった割合")
    for a in ax.flat:
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi * 1.12)
        a.text(0.5, hi * 1.1, "外の世界なし", ha="center", va="top", fontsize=9, color="#666666")
        a.text(3.5, hi * 1.1, "外の世界あり", ha="center", va="top", fontsize=9, color="#666666")
    fig.suptitle("白紙のノヴァとニアを会話させたら（各条件3組・250ターン）", fontsize=14)
    fig.tight_layout()
    out = ROOT / "results" / "dialogue_summary.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
