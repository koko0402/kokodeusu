"""body_life.py と thought_move.py の結果を集計し、1枚の図にする。

    python experiments/plot_body_life.py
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
RES = ROOT / "results/body_life"
for f in ("Noto Sans CJK JP", "Hiragino Sans", "IPAexGothic", "IPAPGothic", "IPAGothic", "Yu Gothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

LAB = {"rule": "人が書いた決まり（目安）", "learn": "学習あり", "shuffle": "ごほうびがでたらめ", "nolearn": "学習なし"}
COL = {"rule": "#8a8f99", "learn": "#c2410c", "shuffle": "#2c6fb0", "nolearn": "#1c2433"}
STY = {"rule": ":", "learn": "-", "shuffle": "--", "nolearn": "-."}
NEEDS, PLACES = ["空腹", "疲れ", "さみしさ", "退屈"], ["食卓", "寝床", "友だち", "猫", "本棚"]
NEED_OF = np.array([0, 1, 2, 3, 3])


def visits(d) -> tuple[np.ndarray, np.ndarray]:
    """何かをし始めた瞬間ごとに、それがその個体のいちばん強い欲求に合っていたか。戻り値 (秒, 個体, 合っていたか)"""
    do, lv = d["doing"], d["level"]
    out = []
    for m in range(do.shape[1]):
        # 2秒以上続いたものだけを数える（通りすがりを除く）
        change = np.flatnonzero(np.diff(np.r_[-1, do[:, m], -1]) != 0)
        for s, e in zip(change[:-1], change[1:]):
            if do[s, m] >= 0 and e - s >= 2:
                out.append((s, m, NEED_OF[do[s, m]] == lv[max(s - 1, 0), m].argmax()))
    return np.array(out)


def box_ci(x: np.ndarray, rng) -> tuple[float, float, float]:
    """箱（4体1組）を単位にした平均と95%区間（ブートストラップ）"""
    b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
    return float(x.mean()), *np.percentile(b, [2.5, 97.5]).tolist()


def main() -> None:
    rng = np.random.default_rng(0)
    data = {}
    for c in LAB:
        fs = sorted(RES.glob(f"{c}_*.npz"))
        if fs:
            data[c] = [np.load(f) for f in fs]
    stats: dict = {}
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    # A 欲求の平均
    for c, ds in data.items():
        y = np.concatenate([d["level"].mean(2).reshape(len(d["level"]), -1, 4).mean(2) for d in ds], axis=1)
        T = len(y) // 60
        m = y[: T * 60].reshape(T, 60, -1).mean(1)
        ax[0, 0].plot(np.arange(T) + 0.5, m.mean(1), color=COL[c], ls=STY[c], lw=3, label=LAB[c])
        lo, hi = np.percentile(m[:, rng.integers(0, m.shape[1], (1000, m.shape[1]))].mean(2), [2.5, 97.5], axis=1)
        ax[0, 0].fill_between(np.arange(T) + 0.5, lo, hi, color=COL[c], alpha=0.13, lw=0)
        stats[c] = {"箱の数": y.shape[1], "分": T, "欲求_最後の10分": box_ci(y[-600:].mean(0), rng), "欲求_最初の5分": box_ci(y[:300].mean(0), rng)}
    ax[0, 0].set(xlabel="箱庭で過ごした時間（分）", ylabel="欲求の強さの平均（低いほど満ちている）", title="A  学ぶと、困っている時間が減るか", ylim=(0, None))
    ax[0, 0].legend(frameon=False, fontsize=12)
    # B 選んだ行動が合っていた割合
    for c, ds in data.items():
        first, last = [], []
        for d in ds:
            v = visits(d)
            T = len(d["level"])
            for b in range(d["level"].shape[1] // 4):
                q = v[v[:, 1] // 4 == b]
                first.append(q[q[:, 0] < 300, 2].mean())
                last.append(q[q[:, 0] >= T - 600, 2].mean())
        stats[c]["合った割合_最初の5分"], stats[c]["合った割合_最後の10分"] = box_ci(np.array(first), rng), box_ci(np.array(last), rng)
    for i, c in enumerate(data):
        for j, (k, al) in enumerate((("合った割合_最初の5分", 0.35), ("合った割合_最後の10分", 1.0))):
            m, lo, hi = stats[c][k]
            ax[0, 1].bar(i + (j - 0.5) * 0.38, m, 0.35, color=COL[c], alpha=al, yerr=[[m - lo], [hi - m]], error_kw={"lw": 2, "ecolor": "#444"})
            ax[0, 1].text(i + (j - 0.5) * 0.38, hi + 0.015, f"{m:.0%}", ha="center", fontsize=12)
    ax[0, 1].set_xticks(range(len(data)), [LAB[c].replace("（", "\n（").replace("がで", "が\nで") for c in data])
    ax[0, 1].set(ylabel="いちばん強い欲求に合った行動の割合", title="B  必要なことを選べたか（薄い色＝最初の5分、濃い色＝最後の10分）", ylim=(0, 1))
    # C 学んだ結合
    if "learn" in data:
        w = np.concatenate([d["w"][-1] for d in data["learn"]])
        a = ax[1, 0]
        im = a.imshow(w.mean(0), cmap="Oranges", vmin=0, vmax=1.6)
        for q in range(4):
            for k in range(5):
                v = w.mean(0)[q, k]
                a.text(k, q, f"{v:.2f}", ha="center", va="center", color="white" if v > 1 else "#222", fontsize=14)
        a.set_xticks(range(5), PLACES)
        a.set_yticks(range(4), NEEDS)
        a.set_title(f"C  学んだ結びつき（{len(w)}体の平均。始まりは全部0.45）")
        fig.colorbar(im, ax=a, shrink=0.75)
        stats["結合"] = {"平均": w.mean(0).round(3).tolist(),
                       "正しい行動が最大だった割合": {NEEDS[q]: float(np.mean(NEED_OF[w[:, q].argmax(1)] == q)) for q in range(4)},
                       "退屈のとき 猫 が 本棚 より強い個体": int((w[:, 3, 3] > w[:, 3, 4]).sum()), "個体": len(w)}
    # D 考え → 行動
    rows = [r for f in sorted(RES.glob("thought_*.json")) for r in json.loads(f.read_text())["rows"]]
    a = ax[1, 1]
    if rows:
        kinds = [("taught", "体験と一緒に\n鳴った言葉"), ("related", "連想でつながる\nだけの言葉")]
        for j, cut in enumerate((True, False)):
            for i, (k, _) in enumerate(kinds):
                who = sorted({r[0] for r in rows})
                per = np.array([np.mean([r[2] == r[5] for r in rows if r[0] == w0 and r[3] == k and r[4] == cut]) for w0 in who])
                m, lo, hi = box_ci(per, rng)
                stats.setdefault("考え", {})[f"{k}_{'切断' if cut else 'あり'}"] = (m, lo, hi)
                a.bar(i + (j - 0.5) * 0.38, m, 0.35, color="#8a8f99" if cut else "#c2410c", yerr=[[m - lo], [hi - m]], error_kw={"lw": 2, "ecolor": "#444"},
                      label=("考えと行動の結びつきを切る" if cut else "結びつきあり") if i == 0 else None)
                a.text(i + (j - 0.5) * 0.38, hi + 0.015, f"{m:.0%}", ha="center", fontsize=12)
        a.axhline(0.2, color="#444", lw=1.2, ls=":")
        a.text(1.42, 0.21, "偶然 20%", ha="right", fontsize=12)
        a.set_xticks(range(2), [t for _, t in kinds])
        a.set(ylim=(0, 1), ylabel="言葉に合った行動を選んだ割合")
        a.legend(frameon=False, fontsize=12)
        stats["考え"]["個体"] = len({r[0] for r in rows})
    a.set_title("D  頭の中で言葉を1つ鳴らすと、行き先が変わるか")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(RES / "summary.png", dpi=130)
    (RES / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
