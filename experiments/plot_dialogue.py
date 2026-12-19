"""dialogue.py の結果を1枚の図にまとめる。

    python experiments/plot_dialogue.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

for f in ("Noto Sans CJK JP", "Hiragino Sans", "IPAexGothic", "Yu Gothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

LABEL = {"solo": "ひとり", "talk": "会話", "talk_v": "会話＋快不快", "tape_v": "録音を聞く\n＋快不快"}
OLD = {"A": "ノヴァ", "B": "ニア", "C": "ルカ"}  # 名前をつける前の結果ファイル用
COLOR = {"solo": "#8c8c8c", "talk": "#2f6db5", "talk_v": "#d9822b", "tape_v": "#8a5bb0"}


def main() -> None:
    files = sorted((ROOT / "results").glob("dialogue_seed*.json"))
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not runs:
        sys.exit("results/dialogue_seed*.json がありません")
    conds = [c for c in LABEL if c in runs[0]["conds"]]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    x = np.arange(len(conds))

    def bars(a, key_fn, title, ylabel, ref=None):
        vals = np.array([[key_fn(r["conds"][c]) for c in conds] for r in runs], dtype=float)
        a.bar(x, vals.mean(axis=0), color=[COLOR[c] for c in conds], alpha=0.85, width=0.6)
        for v in vals:
            a.scatter(x, v, color="black", s=14, zorder=3)
        if ref is not None:
            a.axhline(ref, color="black", lw=0.8, ls="--")
        a.set_xticks(x, [LABEL[c] for c in conds])
        a.set_title(title, fontsize=12, loc="left")
        a.set_ylabel(ylabel)
        a.spines[["top", "right"]].set_visible(False)

    bars(ax[0, 0], lambda r: r["cos_curve"][-1]["cos"],
         "① 2体の連想の結合はどれだけ似たか", "コサイン類似度（1＝同じ）")
    bars(ax[0, 1], lambda r: list(r["personality"]["index"].values())[0],
         "② 個性の指数（2体の差 ÷ 同じ個体の測りなおしの差）", "1より上＝その個体らしさがある", ref=1.0)
    bars(ax[1, 0], lambda r: r["mesh_last"],
         "③ 会話の噛み合い（最後の1/6）", "返事が自分の話とつながった割合")

    a = ax[1, 1]
    for r in runs:
        for cond, ls in (("talk_v", "-"), ("tape_v", ":")):
            like = r["conds"].get(cond, {}).get("like", {})
            for k, v in like.items():
                lab = f"{OLD.get(k, k)}（{LABEL[cond].replace(chr(10), '')}）" if r is runs[0] else None
                a.plot(v["mood_log"], ls=ls, color=COLOR[cond], alpha=0.7, lw=1.2, label=lab)
    a.set_title("④ 機嫌（わかってもらえた割合の移動平均）", fontsize=12, loc="left")
    a.set_xlabel("自分が返事を受け取った回数")
    a.set_ylabel("機嫌")
    a.legend(fontsize=9, frameon=False)
    a.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"白紙の2体を会話させたら（{len(runs)}組・各{runs[0]['turns']}ターン）", fontsize=14)
    fig.tight_layout()
    out = ROOT / "results" / "dialogue_summary.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
