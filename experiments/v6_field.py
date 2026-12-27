"""意味の場を大きく・長く学ばせて、返事を選ぶ力（難しい10択）の天井が上がるかを見る。

    python experiments/v6_field.py --d 512 --epochs 6     # → results/v6_flow_d512_e6.npz と .json

語・語順・結びつきの細胞は第4版のもの（v4_flow.npz）をそのまま使い、意味の場だけを学び直す。
比べるのは、調整用の会話1,500場面と試験の会話3,000場面の難しい10択
（本当の返事を、同じ会話のほかの発言9つと比べて選べるか。第4版は44%）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"


def hard_ten(field, fired, utts, rows, dlg, seed=1):
    from experiments.v3_stage1 import ctx  # noqa: F401
    rng = np.random.default_rng(seed)
    h = field.context(fired, rows)[0]
    hit = []
    for i, r in enumerate(rows):
        same = np.where(dlg == dlg[r[3]])[0]
        same = same[(same != r[3]) & (same != r[0])]
        ids = np.concatenate([[r[3]], rng.choice(same, 9, replace=len(same) < 9)])
        y = field.reply(fired, ids)[0]
        hit.append(int((y @ h[i]).argmax()) == 0)
    return float(np.mean(hit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=1.0, help="教材の会話のうち使う割合（量の効きを見る）")
    a = ap.parse_args()
    from brain.core.flow import FlowCells, FlowField
    from experiments.v3_stage1 import load_corpus
    from experiments.v4_train import split, train
    words, utts, dlg, test = load_corpus()
    P, Va, T = split(utts, dlg, test)
    z = np.load(R / "v4_flow.npz")
    cells = FlowCells(len(words))
    cells.load_state(z)
    fired = cells.hear(utts)
    va = Va[np.random.default_rng(4).choice(len(Va), 1500, replace=False)]
    te = T[np.random.default_rng(5).choice(len(T), 3000, replace=False)]
    old = FlowField(cells.n, seed=int(z["seed"]))
    old.load_state(z)
    res = {"第4版": {"調整用": hard_ten(old, fired, utts, va, dlg), "試験": hard_ten(old, fired, utts, te, dlg)}}
    print(res, flush=True)
    del old
    if a.frac < 1:
        keep = np.random.default_rng(7).random(int(dlg.max()) + 1) < a.frac
        P = P[keep[dlg[P[:, 3]]]]
    field = FlowField(cells.n, d=a.d, seed=0)
    train(field, fired, P, dlg, epochs=a.epochs, lr=a.lr)
    name = f"d{a.d}_e{a.epochs}" + (f"_frac{a.frac}" if a.frac < 1 else "")
    res[name] = {"調整用": hard_ten(field, fired, utts, va, dlg), "試験": hard_ten(field, fired, utts, te, dlg)}
    print(res, flush=True)
    np.savez(R / f"v6_flow_{name}.npz", cond="full", seed=0, **cells.state(), **field.state())
    (R / f"v6_field_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
