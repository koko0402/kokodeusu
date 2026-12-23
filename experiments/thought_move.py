"""仮説H18：考えたこと（概念の発火）で、体の行き先が変わるか（2026-12-22）。

body_life.py で欲求と行動の結びつきを覚えた4体に、P1 の考える回路（Thinker、118概念）をつなぐ。

  1. 育てる   data/experiences.txt の経験を聞かせる（言葉どうしの連想ができる）
  2. 結ぶ     箱庭で暮らしながら、何かをしている間だけ、その場の言葉（食べる・布団・猫…）が皮質で鳴る。
              鳴っている概念と、そのとき燃えている行動の集団のあいだの結合をヘッブ則で育てる。
              最初は結合ゼロ。どの言葉がどの行動かは、プログラムからは教えない
  3. 試す     欲求を全部同じ（0.3）にそろえ、概念を1つだけ0.5秒鳴らし、どの行動が選ばれるか（鳴らし始めて0.3〜1秒）を見る

  試す言葉は3種類。related は経験ファイルから機械的に選ぶ（選び方は related_words）。
    taught   2 で行動と一緒に鳴った言葉
    related  2 では一度も鳴っていないが、経験の中で taught の言葉と一緒に出てきた言葉
    none     結びつく理由のない言葉
  対照：2 の結合を切って同じことをする（cut）

使い方： python experiments/thought_move.py --weights results/body_life/learn_1.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain.core.body_drive import A, N, BodyBrains, DriveConfig, NoisePool  # noqa: E402
from brain.core.garden import PLACES, Garden  # noqa: E402
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENE = [["食べる", "パン"], ["布団", "寝る"], ["友達", "話す"], ["猫", "触る"], ["本", "読む"]]


def episodes() -> list[list[str]]:
    lines = (ROOT / "data/experiences.txt").read_text(encoding="utf-8").splitlines()
    return [s.split() for s in lines if s.strip() and not s.startswith("#")]


def related_words(eps) -> tuple[dict[str, int], list[str]]:
    """taught の言葉と同じ出来事に出た回数が、ある場所だけ2回以上で、ほかの場所の合計の2倍以上ある言葉。
    どの場所の言葉とも一度も一緒に出ていない言葉は none。"""
    words = sorted({w for e in eps for w in e})
    taught = {w for s in SCENE for w in s}
    rel, none = {}, []
    for w in words:
        if w in taught:
            continue
        c = np.array([sum(w in e and x in e for e in eps for x in s) for s in SCENE])
        if c.max() >= 2 and c.max() >= 2 * (c.sum() - c.max()):
            rel[w] = int(c.argmax())
        elif c.sum() == 0:
            none.append(w)
    return rel, none


class ThoughtLink:
    """皮質の概念の集団 → 行動の集団。はじめはゼロ。"""

    def __init__(self, thinkers: list[Thinker], lr: float = 0.004, w_max: float = 1.0) -> None:
        self.th = thinkers
        self.w = [np.zeros((t.nc, A), np.float32) for t in thinkers]
        self.x = [np.zeros(t.nc, np.float32) for t in thinkers]
        self.lr, self.w_max = lr, w_max
        self.cur = np.zeros((len(thinkers), A), np.float32)

    def step(self, ext: list, y: np.ndarray, doing: np.ndarray, learn: bool) -> np.ndarray:
        self.cur *= 0.98                       # 50ms で抜ける電流
        for i, t in enumerate(self.th):
            hear = learn and doing[i] >= 0
            if learn and not hear:             # 暮らしの段階では、何かをしている間だけ計算する
                continue
            t.workspace = not hear
            sc, _ = t.step(ext[i], learn=hear)
            if sc.any():
                self.cur[i] += self.w[i][sc].sum(0) * 0.1
            if hear:
                self.x[i] *= 0.98
                self.x[i][sc] += 1.0
                # 平均より強く燃えている行動との結合は強まり、弱い行動との結合は弱まる
                dy = y[i] - y[i].mean()
                j = np.flatnonzero(self.x[i] > 2.5)      # 強く鳴っている概念だけ（弱い余韻では結ばない）
                self.w[i][j] = np.clip(self.w[i][j] + self.lr * self.x[i][j, None] * dy[None], 0, self.w_max)
        return self.cur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "results/body_life/learn_1.npz")
    ap.add_argument("--box", type=int, default=0)
    ap.add_argument("--live", type=float, default=15, help="2 の長さ（分）")
    ap.add_argument("--hear", type=float, default=10, help="1つの場所の言葉を聞く長さの上限（秒）")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results/body_life")
    a = ap.parse_args()
    t0 = time.time()
    eps = episodes()
    concepts = sorted({w for e in eps for w in e})
    rng = np.random.default_rng(a.box + 50)
    ths = []
    for i in range(4):
        t = Thinker(concepts, ThinkerConfig(seed=a.box * 10 + i))
        t.C.rng = t.G.rng = NoisePool(np.random.default_rng(a.box * 10 + i))   # 乱数を速くする
        cache = ROOT / f"results/assoc_seed_thought{a.box * 10 + i}_{a.passes}.npz"
        if cache.exists():
            t.assoc.w = np.load(cache)["w"]
        else:
            for _ in range(a.passes):
                for e in rng.permutation(len(eps)):
                    t.experience(eps[e])
            np.savez_compressed(cache, w=t.assoc.w)
        t.assoc.learning = False
        ths.append(t)
    print(f"1 育てた {time.time() - t0:.0f}秒", flush=True)

    b = BodyBrains(Garden(), 1, 900 + a.box, DriveConfig(learn=False))
    w = np.load(a.weights)["w"][-1][a.box * 4:a.box * 4 + 4]
    b.w[:] = np.repeat(np.repeat(w, N, axis=1), N, axis=2)
    link = ThoughtLink(ths)
    ix = ths[0].index
    done = np.zeros((4, A))
    for t in range(int(a.live * 60000)):
        ext = [0.0] * 4
        for i in range(4):
            if b.doing[i] >= 0:
                s = SCENE[b.doing[i]]
                done[i, b.doing[i]] += 1
                if done[i, b.doing[i]] <= a.hear * 1000:   # 同じ場所の言葉は、聞き慣れたらもう結ばない
                    ext[i] = np.where(ths[i].of_c == ix[s[(t // 100) % len(s)]], 30.0, 0.0).astype(np.float32)
        # この段階では、考えはまだ体を動かさない（結合を育てるだけ）
        fresh = np.array([b.doing[i] if b.doing[i] >= 0 and done[i, b.doing[i]] <= a.hear * 1000 else -1 for i in range(4)])
        link.step(ext, b.r_act / 50.0, fresh, True)
        b.step()
        if t % 60000 == 59999:
            print(f"2 {t // 60000 + 1}分 {time.time() - t0:.0f}秒", (done / 1000).round(0).tolist(), flush=True)

    rel, none = related_words(eps)
    tests = [(w, k, "taught") for k, s in enumerate(SCENE) for w in s] + [(w, k, "related") for w, k in rel.items()] \
        + [(w, -1, "none") for w in rng.permutation(none)[:10]]
    print("related", {PLACES[k]: [w for w, j in rel.items() if j == k] for k in range(A)}, flush=True)
    rows = []
    for cut in (False, True):
        for r in range(a.reps):
            for word, k, kind in tests:
                for t in ths:
                    t.reset_activity()
                b.act.reset()
                b.nmda[:] = 0
                b.slow[:] = rng.standard_normal((4, A)) * b.cfg.slow_noise
                link.cur[:] = 0
                b.doing[:] = -1
                score = np.zeros((4, A))
                for t in range(1000):
                    b.level[:] = 0.3
                    e = np.where(ths[0].of_c == ix[word], 30.0, 0.0).astype(np.float32) if t < 500 else 0.0
                    b.thought = 0.0 if cut else link.step([e] * 4, None, b.doing, False)
                    b.step()
                    if 300 <= t < 1000:
                        score += b.r_act
                for i in range(4):
                    rows.append([a.box * 4 + i, word, k, kind, cut, int(score[i].argmax()) if score[i].max() > 3500 else -1])
        sub = [x for x in rows if x[4] == cut]
        for kind in ("taught", "related"):
            z = [x[2] == x[5] for x in sub if x[3] == kind]
            print("結合なし" if cut else "結合あり", kind, f"{np.mean(z):.2f} ({len(z)})", f"{time.time() - t0:.0f}秒", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"thought_{a.box}.json").write_text(json.dumps(
        {"rows": rows, "done": (done / 1000).tolist(), "places": PLACES, "scene": SCENE,
         "w": [np.array([l[t.of_c == c].mean(0) for c in range(t.m)]).round(3).tolist() for l, t in zip(link.w, ths)],
         "concepts": concepts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
