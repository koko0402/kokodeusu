"""第4版：語順と結びつきを持つ回路に、実際の雑談を読ませて育てる。

    python experiments/v3_corpus.py                       # 先に教材を作る
    python experiments/v4_train.py                        # 全部あり → results/v4_flow.npz（約4分）
    python experiments/v4_train.py --cond words --seed 1  # 条件を変えて比べる

条件（--cond）
    words    語の細胞だけ（語順を持たない。学び方だけが第3版と違う）
    shuffle  語順の細胞はあるが、語の並びをでたらめにして聞かせる（細胞が増えただけの効果を分ける）
    order    語の細胞＋語順の細胞
    full     語の細胞＋語順の細胞＋結びつきの細胞
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.flow import FlowCells, FlowField  # noqa: E402
from experiments.v3_stage1 import load_corpus, pairs  # noqa: E402

CONDS = {"words": (False, False), "shuffle": (True, True), "order": (True, False), "full": (True, True)}


def split(utts, dlg, test, n_val=400):
    """学習・調整・試験の場面。調整用は学習側の会話から400本を抜く（試験の会話には触らない）。"""
    train_d = np.where(~test)[0]
    val = np.zeros(len(test), bool)
    val[np.random.default_rng(99).permutation(train_d)[:n_val]] = True
    return pairs(utts, dlg, ~test & ~val), pairs(utts, dlg, val), pairs(utts, dlg, test)


def grow_cells(utts, dlg, test, cond, V=8000, log=print):
    """語順・結びつきの細胞を、学習側の会話を1回聞かせて育て、全発言の発火を返す。"""
    order, bind = CONDS[cond]
    if cond == "shuffle":
        rng = np.random.default_rng(5)
        utts = [rng.permutation(u) for u in utts]
    cells = FlowCells(V, order=order, bind=bind)
    t = time.time()
    cells.hear([u for u, d in zip(utts, dlg) if not test[d]], learn=True)
    out = cells.hear(utts)
    log(f"  細胞が育った（{time.time() - t:.0f}秒）。1発言あたり {len(out[1]) / len(utts):.1f} 個が発火")
    return cells, out


def replay_order(P, dlg, rng, block=24):
    """思い返す順番。会話ごとに場面を block 個ずつまとめ、まとまりの順はでたらめにする。

    同じ会話の中の別の返事と比べながら学ぶと、口ぐせや会話全体の話題ではなく、
    直前の話の中身で見分けるようになる（調整用の会話で確認）。"""
    d = dlg[P[:, 3]]
    o = np.lexsort((rng.random(len(P)), rng.permutation(int(d.max()) + 1)[d]))
    m = len(o) // block
    return o[:m * block].reshape(m, block)[rng.permutation(m)].ravel()


def train(field, fired, P, dlg, epochs=3, lr=0.1, fail=0.3, batch=1024, seed=0, log=print, band=None):
    rng = np.random.default_rng(seed)
    total, it, t = epochs * (len(P) // batch), 0, time.time()
    for ep in range(epochs):
        o, ls = replay_order(P, dlg, rng), []
        for s in range(0, len(o) - batch, batch):
            rows = P[o[s:s + batch]]
            ls.append(field.learn(fired, rows, lr * max(0.05, 1 - it / total), fail, rng, dlg[rows[:, 3]], band))
            it += 1
        log(f"  意味の場 {ep + 1}周目 ずれ {np.mean(ls[-100:]):.3f}（{time.time() - t:.0f}秒）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=list(CONDS), default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    words, utts, dlg, test = load_corpus()
    P, _, _ = split(utts, dlg, test)
    cells, fired = grow_cells(utts, dlg, test, a.cond, len(words))
    field = FlowField(cells.n, seed=a.seed)
    train(field, fired, P, dlg, seed=a.seed)
    out = Path(a.out) if a.out else ROOT / "results" / ("v4_flow.npz" if a.cond == "full" else f"v4_{a.cond}.npz")
    np.savez(out, cond=a.cond, seed=a.seed, **cells.state(), **field.state())
    print("保存:", out)


if __name__ == "__main__":
    main()
