"""talk_life.py の結果（results/talk_life/talk_*.json）を集計し、図と要約にする。

使い方： python experiments/plot_talk_life.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

FONT = next((f for f in ("IPAPGothic", "Hiragino Sans", "IPAGothic") if any(x.name == f for x in font_manager.fontManager.ttflist)), "sans-serif")
RES = Path(__file__).resolve().parents[1] / "results/talk_life"
plt.rcParams.update({"font.family": FONT, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
RED, BLUE, INK, GREY = "#c2410c", "#2b6cb0", "#1a2233", "#8b909c"
KINDS = ["はい・いいえ", "気分", "自分から", "何してる", "どこ行く", "困りごと", "誘い", "あいさつ"]
CONDS = [("free", "聞いて覚える", RED, "-"), ("untaught", "先生に教わっていない", BLUE, "--"), ("deaf", "人の言葉から覚えない", INK, "-.")]


def same(row: list, k: int) -> float:
    """4体の6通りの組のうち、k を同じ言葉で呼ぶ組の割合"""
    return float(np.mean([bool(a[k]) and a[k] == b[k] for a, b in itertools.combinations(row, 2)]))


def ci(boxes: list[float]) -> list[float]:
    """箱ごとの値を引き直して95%の範囲を出す"""
    r = np.random.default_rng(0)
    x = np.array(boxes)
    m = x[r.integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main() -> None:
    D = [json.loads(f.read_text()) for f in sorted(RES.glob("talk_*.json"))]
    out: dict = {"箱の数": len(D)}
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    p = ax[0, 0]
    c = np.array([[v for _, v in d["curve"]] for d in D])
    x = [n for n, _ in D[0]["curve"]]
    for y in c:
        p.plot(x, y, color=RED, alpha=0.3, lw=1.2)
    p.plot(x, c.mean(0), color=RED, lw=3)
    p.set(ylim=(0, 1), xlabel="教わった回数（1体あたり、復習を含む）", ylabel="正しく答えた割合", title="A  教師あり：毎日の小テスト（先生なし）")

    p = ax[0, 1]
    y = np.arange(len(KINDS))
    for j, (key, lab, col) in enumerate([("試験", "体の感じあり", RED), ("試験_体の感じをすり替え", "体の感じを別の場面のものにすり替え", GREY)]):
        v = [np.mean([r[5] for d in D for r in d[key] if r[1] == k]) for k in KINDS]
        p.barh(y + (j - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for yy, a in zip(y, v):
            p.text(a + 0.01, yy + (j - 0.5) * 0.38, f"{a:.0%}", va="center", fontsize=11)
        out[key] = dict(zip(KINDS, np.round(v, 3).tolist())) | {"全体": ci([np.mean([r[5] for r in d[key]]) for d in D])}
    p.set_yticks(y, KINDS)
    p.invert_yaxis()
    p.set(xlim=(0, 1.12), title="B  先生なしの試験（初めての暮らしの中で）")
    p.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    out["試験_教師なしの後"] = ci([np.mean([r[5] for r in d["試験_教師なしの後"]]) for d in D])

    p = ax[1, 0]
    for key, lab, col, ls in CONDS:
        m = np.array([[same(row, 3) for row in d[key]["names"]] for d in D])
        p.plot(np.arange(m.shape[1]) + 1, m.mean(0), color=col, ls=ls, lw=3, label=lab)
        out[f"呼び名の一致_{key}"] = ci(m[:, -1].tolist())
        out[f"本棚の呼び名の一致_{key}"] = ci([same(d[key]["names"][-1], 4) for d in D])
        out[f"呼び名_{key}"] = [d[key]["names"][-1] for d in D]
    p.set(ylim=(0, 1.02), xlabel="先生がいなくなってからの時間（分）", ylabel="同じ名前で呼ぶ組の割合", title="C  教師なし：猫の呼び名がそろうか")
    p.legend(frameon=False)

    p = ax[1, 1]
    for j, (key, lab, col, _) in enumerate(CONDS):
        for g, ks in enumerate([(0, 1, 2), (3,)]):
            # 呼び名がまだない相手からは何も聞こえないので、聞こえたときだけ数える
            hit = [[r[1] == r[3] for r in d[key]["go"] if r[1] in ks and r[2]] for d in D]
            v = ci([np.mean(h) for h in hit if h])
            out[f"聞こえた回数_{key}_{g}"] = sum(map(len, hit))
            p.bar(g + (j - 1) * 0.27, v[0], 0.25, color=col, label=lab if g == 0 else None)
            p.errorbar(g + (j - 1) * 0.27, v[0], [[v[0] - v[1]], [v[2] - v[0]]], color="#555", lw=2)
            p.text(g + (j - 1) * 0.27, v[2] + 0.02, f"{v[0]:.0%}", ha="center", fontsize=11)
            out[f"行き先_{key}_{'教わった言葉' if g == 0 else '自分たちの言葉'}"] = v
    p.axhline(0.2, color=GREY, ls=":", lw=1.5)
    p.text(1.42, 0.215, "偶然", color=GREY, ha="right")
    p.set_xticks([0, 1], ["食卓・寝床・友だち\n（先生が言葉を教えた）", "猫\n（先生は教えていない）"])
    p.set(ylim=(0, 1.05), ylabel="呼ばれた場所を選んだ割合", title="D  仲間の言葉を聞いて、体がそこへ向かうか")
    p.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()
    fig.savefig(RES / "summary.png", dpi=130)
    (RES / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
