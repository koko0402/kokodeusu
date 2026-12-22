"""library.py の結果を1枚の図にまとめる。

    python experiments/plot_library.py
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

ORDER = [("none", "図書館なし", "#9a9a9a"), ("free", "自由に読む", "#c76a1c"), ("same", "全員同じ本", "#2f6db5")]


def main() -> None:
    res: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((ROOT / "results" / "library").glob("*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        res[d["cond"]].append(d)
    conds = [o for o in ORDER if o[0] in res]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))

    def bars(a, fn, title, ylabel):
        for i, (c, _, col) in enumerate(conds):
            v = np.array([fn(r) for r in res[c]], dtype=float)
            a.bar(i, v.mean(), color=col, width=0.6)
            a.scatter(np.full(v.size, i), v, color="black", s=14, zorder=3)
        a.set_xticks(x, [o[1] for o in conds])
        a.set_title(title, fontsize=12, loc="left")
        a.set_ylabel(ylabel)
        a.spines[["top", "right"]].set_visible(False)

    bars(ax[0], lambda r: r["grammar_rate"], "① 助詞・接続語が入ったひと言（最後の1/3）", "割合")
    bars(ax[1], lambda r: float(np.mean(list(r["speech_index"].values()))),
         "② 話し方の個性（1より上＝その個体らしさ）", "4体の組の平均")
    ax[1].axhline(1.0, color="black", lw=0.8, ls="--")

    a = ax[2]
    for c, lab, col in conds:
        if c == "none":
            continue
        xs, ys = [], []
        for r in res[c]:
            for v in r["per_agent"].values():
                xs.append(v["n_read"])
                ys.append(v["grammar_rate"])
        a.scatter(xs, ys, color=col, label=lab, s=30, alpha=0.8)
    a.set_title("③ 読んだ文の数と、その個体の文らしさ", fontsize=12, loc="left")
    a.set_xlabel("読んだ文の数（250ターンで）")
    a.set_ylabel("助詞・接続語が入ったひと言の割合")
    a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("本の図書館と言語野（4体・各条件3組・250ターン）", fontsize=14)
    fig.tight_layout()
    out = ROOT / "results" / "library_summary.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
