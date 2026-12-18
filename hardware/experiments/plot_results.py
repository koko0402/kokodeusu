"""実験A・B の結果と、符号化のようすを図にする。

    python experiments/plot_results.py
    → results/explore_summary.png, results/orient_summary.png, results/encoders_demo.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW))
from body.encoders import CochleaEncoder, RetinaEncoder, SonarEncoder  # noqa: E402
from body.world import World  # noqa: E402

RES = HW / "results"
for f in ["Hiragino Sans", "IPAGothic", "Noto Sans CJK JP", "Yu Gothic"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5})
INK, QUIET, ACCENT, GREY, WARN = "#222222", "#777777", "#2f6fdf", "#b8b8b8", "#d4660f"


def bars(ax, summary, names, key, scale, xlabel, title, highlight=0):
    """横向きの棒グラフ（条件名が長いので縦に並べる）。棒＝平均、点＝各回。"""
    allv = [[v[key] * scale for s, v in summary[n].items() if s.startswith("seed")] for n in names]
    top = max(max(v) for v in allv)
    for i, vals in enumerate(allv):
        y = len(names) - 1 - i
        ax.barh(y, np.mean(vals), color=ACCENT if i == highlight else GREY, height=0.62)
        ax.scatter(vals, np.full(len(vals), y), s=10, color=INK, zorder=3)
        ax.text(top * 1.04, y, f"{np.mean(vals):.1f}", va="center", fontsize=10, color=INK,
                fontweight="bold" if i == highlight else "normal")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1], fontsize=9.5)
    ax.set_xlim(0, top * 1.2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=11.5)


def explore() -> None:
    summary = json.loads((RES / "explore.json").read_text())
    keys = summary["_meta"]["keys"]
    names = [k for k in keys]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.32, wspace=0.55)
    bars(fig.add_subplot(gs[0, 0]), summary, names, "coverage", 100, "部屋のうち通った割合 [%]",
         "1. 動き回れた広さ\n（120秒、棒＝5回の平均、点＝各回）")
    bars(fig.add_subplot(gs[0, 1]), summary, names, "touching_frac", 100, "何かに触れていた時間 [%]",
         "2. 壁や箱に押しつけていた時間\n（動けなくなっていた時間）")
    bars(fig.add_subplot(gs[0, 2]), summary, names, "collisions_per_min", 1, "ぶつかった回数 [回/分]",
         "3. ぶつかった回数\n（触れ始めた回数）")
    for j, n in enumerate(["全部あり", "前の超音波なし", "超音波なし"]):
        ax = fig.add_subplot(gs[1, j])
        d = np.load(RES / f"explore_raw_{keys[n]}.npz")
        size = float(d["size"])
        ax.add_patch(plt.Rectangle((0, 0), size, size, fill=False, color=INK, lw=1.5))
        for b in d["boxes"]:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], color="#cfd6de"))
        t = d["t"]
        sc = ax.scatter(d["x"], d["y"], c=t, cmap="viridis", s=1.5)
        ax.plot(d["x"][0], d["y"][0], "o", color=WARN, ms=7)
        ax.set_aspect("equal")
        ax.set_xlim(-0.05, size + 0.05)
        ax.set_ylim(-0.05, size + 0.05)
        ax.set_xticks([])
        ax.set_yticks([])
        m = summary[n]["seed0"]
        ax.set_title(f"{4 + j}. 通った道：{n}（1回目）\n広さ {m['coverage']*100:.0f}%・触れていた時間 {m['touching_frac']*100:.0f}%",
                     loc="left", fontsize=11)
    cb = fig.colorbar(sc, ax=fig.axes[-3:], shrink=0.6, location="right", pad=0.02)
    cb.set_label("時間 [秒]（オレンジの点がスタート）")
    fig.suptitle("実験A：仮想の部屋（3m 四方・箱5個・歩き回る人）で反射の回路だけで動かした結果", x=0.02, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(RES / "explore_summary.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 回路の中のようす（全部あり、はじめの20秒）
    d = np.load(RES / f"explore_raw_{keys['全部あり']}.npz")
    t = d["t"]
    sel = t <= 20
    fig, axs = plt.subplots(4, 1, figsize=(12, 8.5), sharex=True, gridspec_kw={"hspace": 0.25})
    axs[0].plot(t[sel], d["pan"][sel], color=ACCENT)
    axs[0].set_ylabel("首の角度 [°]\n（左が＋）")
    axs[0].set_title("回路の中のようす（全部あり・最初の20秒）", loc="left", fontsize=12)
    axs[1].plot(t[sel], d["sonar"][sel], color=INK, lw=1)
    axs[1].axhline(40, color=WARN, ls="--", lw=1)
    axs[1].text(0.2, 44, "これより近いと「危険」", color=WARN, fontsize=9)
    axs[1].set_ylabel("超音波 [cm]")
    axs[1].set_ylim(0, 200)
    for k, c in (("rate_CPG左", ACCENT), ("rate_CPG右", GREY)):
        axs[2].plot(t[sel], d[k][sel], color=c, label=k[5:])
    axs[2].set_ylabel("発火率 [Hz]")
    axs[2].legend(loc="upper right", ncol=2, frameon=False)
    for k, c in (("rate_前進", ACCENT), ("rate_危険", WARN), ("rate_曲がる左", "#1a7f37"), ("rate_曲がる右", "#8250df"),
                 ("rate_下がる", INK)):
        axs[3].plot(t[sel], d[k][sel], color=c, label=k[5:], lw=1.2)
    axs[3].set_ylabel("発火率 [Hz]")
    axs[3].set_xlabel("時間 [秒]")
    axs[3].legend(loc="upper right", ncol=5, frameon=False)
    fig.savefig(RES / "explore_activity.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def orient() -> None:
    summary = json.loads((RES / "orient.json").read_text())
    keys = summary["_meta"]["keys"]
    names = list(keys)
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.7], hspace=0.5, wspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    bars(ax, summary, names, "visible_frac", 100, "人が視野に入っていた時間 [%]", "1. 人を視野に入れていた時間\n（60秒、3回）")
    ax2 = fig.add_subplot(gs[1, 0])
    bars(ax2, summary, names, "abs_err_deg_when_visible", 1, "首の向きとのずれ [°]", "2. 視野に入っているときのずれ\n（小さいほど正面にとらえている）")
    for j, n in enumerate(names[:2]):
        a = fig.add_subplot(gs[j, 1])
        d = np.load(RES / f"orient_raw_{keys[n]}.npz")
        t = d["t"]
        half = 33
        a.axhspan(-half, half, color="#eef4ff")
        a.plot(t, d["bearing"], color=INK, lw=1, label="人の方向（首から見て）")
        a.axhline(0, color=ACCENT, lw=1)
        talk = d["talking"].astype(bool)
        a.fill_between(t, -180, -165, where=talk, color=WARN, step="mid", label="人が声を出している")
        a.set_ylim(-180, 180)
        a.set_ylabel("角度 [°]")
        a.set_title(f"{3 + j}. {n}：人の方向（0° が首の正面、青い帯が視野）", loc="left", fontsize=11)
        a.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
    a.set_xlabel("時間 [秒]")
    fig.suptitle("実験B：止まったまま首だけで、歩き回る人の方を向けるか（定位反射）", x=0.02, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.savefig(RES / "orient_summary.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def encoders_demo() -> None:
    rng = np.random.default_rng(0)
    w = World(seed=3)
    w.robot.x, w.robot.y, w.robot.th = 0.6, 0.6, np.deg2rad(45)
    p = w.person
    p.x, p.y = 1.3, 1.1
    ret = RetinaEncoder(32, 24, rng=rng)
    f0 = w.camera()
    ret.update(f0)
    p.x += 0.06
    f1 = w.camera()
    ret.update(f1)
    ev = ret.last_events
    on = ev[: 32 * 24].reshape(24, 32)
    off = ev[32 * 24:].reshape(24, 32)
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(f1, cmap="gray", vmin=0, vmax=255)
    a.set_title("1. 仮想カメラの画像（64×48）", loc="left")
    a.axis("off")
    a = fig.add_subplot(gs[0, 1])
    a.imshow(on - off, cmap="bwr_r", vmin=-3, vmax=3)
    a.set_title("2. 網膜の発火（人が6cm動いた1コマ）\n赤＝暗くなった(OFF) 青＝明るくなった(ON)", loc="left", fontsize=10.5)
    a.axis("off")
    a = fig.add_subplot(gs[0, 2])
    son = SonarEncoder(danger_cm=40.0)
    ds = np.linspace(2, 200, 400)
    R = []
    for d in ds:
        son.update(d)
        R.append(son.rates.copy() * 1000)
    R = np.array(R)
    for i in range(son.n_place):
        a.plot(ds, R[:, i], color=ACCENT, lw=0.8)
    a.plot(ds, R[:, son.n_place:].mean(1), color=WARN, lw=2.2, label="近いぞ細胞（平均）")
    a.set_xscale("log")
    a.set_xlabel("距離 [cm]（対数）")
    a.set_ylabel("発火率 [Hz]")
    a.set_title("3. 超音波：距離の場所細胞16個（青）", loc="left")
    a.legend(frameon=False, loc="upper right")
    a = fig.add_subplot(gs[1, :])
    co = CochleaEncoder(rng=rng)
    w2 = World(seed=0)
    w2.person.x, w2.person.y = w2.robot.x + 0.5, w2.robot.y
    levels, rates, talk = [], [], []
    w2.person.talking = False
    for k in range(250):                   # 4秒
        w2.person.talking = 60 <= k < 140 or 190 <= k < 220
        w2.robot.vl = w2.robot.vr = 0.6 if k >= 100 else 0.0   # 1.6秒から車輪が回る
        co.update(w2.microphone())
        levels.append(co.level_db.copy())
        rates.append(co.rates.reshape(co.n_bands, co.cpb).mean(1) * 1000)
    rates = np.array(rates).T
    a.imshow(rates, aspect="auto", origin="lower", cmap="magma", extent=[0, 250 * 0.016, 0, co.n_bands])
    a.set_yticks(np.arange(co.n_bands)[::3] + 0.5)
    a.set_yticklabels([f"{int(co.edges[i])}Hz" for i in range(co.n_bands)][::3])
    a.set_xlabel("時間 [秒]")
    a.set_title("4. 蝸牛：帯ごとの発火率。声の鳴り始め（0.96秒・3.04秒）と、車輪が回り始めた音（1.6秒）で発火し、鳴り続けると慣れて弱まる",
                loc="left", fontsize=10.5)
    fig.suptitle("符号化器のようす：センサーの値がどんなスパイクになるか", x=0.02, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(RES / "encoders_demo.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    encoders_demo()
    if (RES / "explore.json").exists():
        explore()
    if (RES / "orient.json").exists():
        orient()
    print("図を results/ に保存しました")
