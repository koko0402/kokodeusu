"""実験E4：問いを持って考える ―― 2つのことをつなぐ答えを自分で見つけるか（仮説 H11）。

「猫と海って、何でつながる？」と聞かれた人は、頭の中で両方を持ったまま考えて
「魚」を思いつく。どちらか1つだけを考えていても、この答えは出にくい。
ここでは、一緒に経験したことのない2つの概念 A と B を「問い」として皮質で弱く押し続け
（前頭前野が問いを保っている状態のまね）、入力なしで3秒考えさせる。
A・B 以外で舞台にいちばん長く燃えた概念を「答え」とし、それが A とも B とも一緒に
経験した概念（つなぐ概念）なら正解とする。

比べる条件
  両方   A と B を両方保つ
  Aだけ  A だけ保つ（B の情報がないのに正解が出るなら、それは偶然か A の連想だけ）
  Bだけ  B だけ保つ

    python experiments/e4_bridge.py --seed 0
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import common as C
from brain.core.drives import run_with_drives


def pairs_with_bridge(th, co, n: int, rng) -> list[tuple[int, int]]:
    m = th.m
    cand = [(a, b) for a in range(m) for b in range(a + 1, m)
            if not co[a, b] and (co[a] & co[b]).any()]
    idx = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
    return [cand[i] for i in idx]


def ask(th, hold: list[int], ms: int, mv: float, keep_off_stage: bool = False, conj: float = 0.0) -> np.ndarray:
    th.reset_activity()
    cb = np.zeros(th.nc, dtype=np.float32)
    for c in hold:
        cb[th.of_c == c] = mv
    th.c_bias = cb
    g = np.ones(th.m, dtype=np.float32)
    if conj > 0:
        # 仮説 H11b：問いの両方から連想が届く概念ほど、舞台の利得が上がる（掛け算＝同時に届いたときだけ）。
        # 樹状突起の非線形性で「2つの入力が同時に来たときだけ強く反応する」のをまねたもの。
        A = th.concept_assoc()
        maps = [A[c] / max(float(A[c].max()), 1e-6) for c in hold]
        prod = np.prod(maps, axis=0) if len(maps) > 1 else maps[0] ** 2
        g += conj * (prod / max(float(prod.max()), 1e-6)).astype(np.float32)
    if keep_off_stage:
        # 問いそのものは舞台に上げず（作業記憶に置いたまま）、そこから連想される概念だけを競わせる
        g[hold] = 0.0
    if (g != 1.0).any():
        th.g_gain = g
    r = run_with_drives(th, None, ms)
    th.c_bias = th.g_gain = None
    return (r["g_hz"] >= 40.0).sum(axis=0).astype(float)   # 概念ごとに燃えていた窓の数


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--ms", type=int, default=3000)
    ap.add_argument("--mv", type=float, default=60.0)
    ap.add_argument("--off-stage", action="store_true")
    ap.add_argument("--conj", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    rng = np.random.default_rng(100 + a.seed)
    th = C.load_thinker(a.seed)
    co, _ = C.context(th)
    trials = []
    hits = {"両方": 0, "Aだけ": 0, "Bだけ": 0}
    chance = []
    for A, B in pairs_with_bridge(th, co, a.n, rng):
        bridge = co[A] & co[B]
        chance.append(bridge.sum() / (th.m - 2))
        row = {"A": th.concepts[A], "B": th.concepts[B],
               "bridges": [th.concepts[j] for j in np.flatnonzero(bridge)]}
        for name, hold in [("両方", [A, B]), ("Aだけ", [A]), ("Bだけ", [B])]:
            t = ask(th, hold, a.ms, a.mv, a.off_stage, a.conj)
            t[[A, B]] = -1
            ans = int(np.argmax(t))
            ok = bool(bridge[ans]) and bool(t[ans] > 0)
            hits[name] += ok
            row[name] = {"answer": th.concepts[ans] if t[ans] > 0 else None, "ok": ok,
                         "top3": [th.concepts[j] for j in np.argsort(-t)[:3]]}
        trials.append(row)
        print(f"{row['A']}と{row['B']}：両方→{row['両方']['answer']}({'○' if row['両方']['ok'] else '×'}) "
              f"Aだけ→{row['Aだけ']['answer']}({'○' if row['Aだけ']['ok'] else '×'}) "
              f"Bだけ→{row['Bだけ']['answer']}({'○' if row['Bだけ']['ok'] else '×'})  つなぐ概念 {'・'.join(row['bridges'])}",
              flush=True)
    n = len(trials)
    summ = {k: v / n for k, v in hits.items()}
    summ["chance"] = float(np.mean(chance))
    print("正解率", {k: f"{v:.0%}" for k, v in summ.items()})
    (C.ROOT / "results" / f"e4_bridge_seed{a.seed}{a.tag}.json").write_text(
        json.dumps({"seed": a.seed, "mv": a.mv, "ms": a.ms, "conj": a.conj, "off_stage": a.off_stage, "summary": summ, "trials": trials}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
