"""curiosity.py の結果を1枚の図にまとめる。

    python experiments/plot_curiosity.py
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

ORDER = [
    ("n2_base", "2体\nそのまま", "#9a9a9a"),
    ("n2_attend", "2体\n＋注意", "#7fa7d6"),
    ("n2_curious", "2体\n＋注意＋好奇心", "#c76a1c"),
    ("n4_base", "4体\nそのまま", "#5c5c5c"),
    ("n4_curious", "4体\n＋注意＋好奇心", "#8a3d0c"),
]


def main() -> None:
    res: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((ROOT / "results" / "curiosity").glob("n*_*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res[f"n{len(d['agents'])}_{d['cond']}"].append(d)
    conds = [o for o in ORDER if o[0] in res]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    def bars(a, fn, title, ylabel, chance=None):
        for i, (c, _, col) in enumerate(conds):
            v = np.array([fn(r) for r in res[c]], dtype=float)
            a.bar(i, v.mean(), color=col, width=0.62)
            a.scatter(np.full(v.size, i), v, color="black", s=14, zorder=3)
            if chance is not None:
                ch = np.array([chance(r) for r in res[c]], dtype=float).mean()
                a.hlines(ch, i - 0.31, i + 0.31, color="black", lw=2, ls=":")
        a.set_xticks(x, [o[1] for o in conds], fontsize=9)
        a.set_title(title, fontsize=12, loc="left")
        a.set_ylabel(ylabel)
        a.spines[["top", "right"]].set_visible(False)

    bars(ax[0, 0], lambda r: r["mesh_world_last"],
         "① 会話の噛み合い（最後の1/3、点線＝偶然の水準）", "返事が相手の話とつながった割合",
         chance=lambda r: r["mesh_world_last_shuffled"])
    bars(ax[0, 1], lambda r: r["meaning_agree"],
         "② 言葉の意味の一致（個体どうし）", "言葉ごとの連想の類似度")
    bars(ax[1, 0], lambda r: float(np.mean(list(r["speech_index"].values()))),
         "③ 話し方の個性（1より上＝その個体らしさ）", "個体の組の平均")
    ax[1, 0].axhline(1.0, color="black", lw=0.8, ls="--")
    bars(ax[1, 1], lambda r: r["n_ask"] / r["turns"] * 100,
         "④ 聞き返しの回数", "100ターンあたり")
    fig.suptitle("相手の言葉を理解しようとする仕組みを入れたら（各条件3組・300ターン）", fontsize=14)
    fig.tight_layout()
    out = ROOT / "results" / "curiosity_summary.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
