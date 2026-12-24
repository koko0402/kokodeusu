"""「なんで？」の実験と会話野の実験の結果を図にする。

  python experiments/plot_why_talk.py
  → results/why_summary.png, results/talk_summary.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

FONT = next((f for f in ("IPAPGothic", "Hiragino Sans", "IPAGothic") if any(x.name == f for x in font_manager.fontManager.ttflist)), "sans-serif")
RES = Path(__file__).resolve().parents[1] / "results"
plt.rcParams.update({"font.family": FONT, "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
INK, GREY = "#1a2233", "#8b909c"
COL = {"好奇心＋考える": "#c2410c", "好奇心だけ": "#f08c4a", "でたらめに聞く": "#2b6cb0", "聞かない": "#6b7280",
       "考えるだけ": "#15803d", "とことん続けて聞く": "#7c3aed", "答えない先生": "#9ca3af"}


def why_fig() -> None:
    d = json.load(open(RES / "why_curiosity.json"))
    res = d["results"]
    conds = list(dict.fromkeys(r["cond"] for r in res))
    get = lambda c, k: np.array([[h[k] for h in r["hist"]] for r in res if r["cond"] == c])  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1.2, 1]))
    fig.suptitle("「なんで？」と聞く回路：1日2回だけ質問できる暮らしを30日（各条件5個体）", fontsize=15, x=0.01, ha="left", color=INK)

    a = ax[0]
    for c in conds:
        if c == "とことん続けて聞く":
            continue
        y = get(c, "acc")
        x = np.arange(1, y.shape[1] + 1)
        a.plot(x, y.mean(0), color=COL[c], lw=2.6 if c == "好奇心＋考える" else 1.8, label=c)
        a.fill_between(x, y.min(0), y.max(0), color=COL[c], alpha=0.12, lw=0)
    a.set_title("なんで？の試験（理由のある71個の出来事）", loc="left", fontsize=12.5)
    a.set_xlabel("日")
    a.set_ylabel("本当の原因を答えられた割合")
    a.set_ylim(0, 1)
    a.legend(frameon=False, fontsize=10.5, loc="upper left")

    a = ax[1]
    show = ["好奇心＋考える", "好奇心だけ", "でたらめに聞く", "聞かない", "考えるだけ", "とことん続けて聞く"]
    keys = [("life", "暮らしでよく出会う\n出来事ほど重く数える"), ("deep", "2段さかのぼって\n正しく答える")]
    w = 0.13
    for i, c in enumerate(show):
        vals = [get(c, k)[:, -1] for k, _ in keys]
        xs = np.arange(len(keys)) + (i - (len(show) - 1) / 2) * w
        a.bar(xs, [v.mean() for v in vals], w * 0.92, color=COL[c], label=c)
        for xx, v in zip(xs, vals):
            a.text(xx, v.mean() + 0.015, f"{v.mean():.2f}", ha="center", fontsize=8.5, color=INK, rotation=90, va="bottom")
    a.set_xticks(range(len(keys)), [t for _, t in keys])
    a.set_ylim(0, 1.12)
    a.set_title("30日目", loc="left", fontsize=12.5)
    a.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")

    a = ax[2]
    for c, ls in (("好奇心＋考える", "-"), ("答えない先生", "--")):
        q = get(c, "asked")
        g = get(c, "gain")
        x = np.arange(1, q.shape[1] + 1)
        a.plot(x, q.mean(0), color=COL[c], lw=2.2, ls=ls, label=f"{c}：質問の数")
    a.set_ylabel("1日の質問の数（最大2）")
    a.set_xlabel("日")
    a.set_ylim(0, 2.2)
    a2 = a.twinx()
    for c, ls in (("好奇心＋考える", "-"), ("答えない先生", "--")):
        g = get(c, "gain")
        a2.plot(np.arange(1, g.shape[1] + 1), g.mean(0), color=INK, lw=1.2, ls=ls, alpha=0.7)
    a2.set_ylabel("好奇心の強さ（黒線）")
    a2.set_ylim(0, 1.6)
    a2.spines["top"].set_visible(False)
    a.set_title("答えてもらえないと、聞かなくなる", loc="left", fontsize=12.5)
    a.legend(frameon=False, fontsize=10, loc="center right")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / "why_summary.png", dpi=130)


def talk_fig() -> None:
    res = json.load(open(RES / "talk_v2.json"))
    v1 = json.load(open(RES / "talk_fluent_v1.json")) if (RES / "talk_fluent_v1.json").exists() else None
    conds = [c for c in ("全部あり", "直前の言葉なし", "枠なし") if any(r["cond"] == c for r in res)]
    n_turns = res[0]["dialogue"]["n"]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.suptitle("会話野 第2版：初めて聞く言い方・会話で一度も聞いていない言葉で、話が噛み合うか",
                 fontsize=14.5, x=0.01, ha="left", color=INK)
    keys = [("exact", "手本どおり"), ("use", "相手の言葉を\n返事に使えた"), ("turns", f"続きの会話\n(8本・{n_turns}ターン)")]
    cols = {"全部あり": "#c2410c", "枠なし": "#6b7280", "直前の言葉なし": "#2b6cb0"}
    a = ax[0]
    w = 0.26
    for i, c in enumerate(conds):
        rs = [r for r in res if r["cond"] == c]
        vals = [np.mean([r["dialogue"]["turns"] if k == "turns" else r["test"][k] for r in rs]) for k, _ in keys]
        xs = np.arange(len(keys)) + (i - (len(conds) - 1) / 2) * w
        a.bar(xs, vals, w * 0.92, color=cols.get(c, GREY), label=f"{c}（{len(rs)}個体）")
        for xx, v in zip(xs, vals):
            a.text(xx, v + 0.015, f"{v:.0%}", ha="center", fontsize=10, color=INK)
    a.set_xticks(range(len(keys)), [t for _, t in keys])
    a.set_ylim(0, 1.3)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=3)
    if v1:
        e1 = np.mean([r["test"]["exact"] for r in v1 if r["cond"] == "全部あり"])
        a.text(0, -0.2, f"参考：第1版（枠も会話の記憶もなし）は、初めての言い方に手本どおり {e1:.0%}。ただし場面の中身の言葉は練習と同じ",
               transform=a.transAxes, fontsize=9.5, color=GREY)
    a = ax[1]
    a.axis("off")
    r0 = next(r for r in res if r["cond"] == "全部あり" and r["seed"] == 0)
    y = 0.99
    a.text(0, y, "続きの会話の台本（全部あり・個体0。{場所}などの言葉は初めて聞くもの）", fontsize=11.5, color=INK, va="top")
    y -= 0.07
    for log in r0["dialogue"]["logs"][:3]:
        for t in log:
            a.text(0, y, f"人：{t['said']}", fontsize=10, color=INK, va="top")
            a.text(0.04, y - 0.042, f"{'○' if t['ok'] else '×'} {t['reply']}", fontsize=10,
                   color="#c2410c" if t["ok"] else GREY, va="top")
            y -= 0.075
        y -= 0.02
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(RES / "talk_summary.png", dpi=130)


if __name__ == "__main__":
    if (RES / "why_curiosity.json").exists():
        why_fig()
    if (RES / "talk_v2.json").exists():
        talk_fig()
