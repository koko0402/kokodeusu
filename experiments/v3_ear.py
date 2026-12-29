"""第3版の改善：自分の文を聞いて確かめる「耳」を、実際の雑談で育てる。

    python experiments/v3_ear.py      # → results/v3_ear.npz（約15分）

耳は文を聞いて、各語をその前後の語から当てる練習をする。
育ったら、同じ長さの人の文の自然さの下位1/4を「これより下は言い直す」目安にする。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import Listener, Vocab  # noqa: E402
from experiments.v3_stage1 import load_corpus  # noqa: E402

OUT = ROOT / "results" / "v3_ear.npz"
SEED = 11


def main(n_utt=200000, batch=1024):
    words, utts, dlg, test = load_corpus()
    voc = Vocab(words)
    ear = Listener(voc, np.random.default_rng(SEED))
    cnt = np.bincount(np.concatenate(utts), minlength=voc.n).astype(np.float64) + 1
    ear.log_freq[:] = np.log(cnt / cnt.sum())
    rng = np.random.default_rng(0)
    train = [i for i in range(len(utts)) if not test[dlg[i]] and len(utts[i]) > 0]
    pick = rng.choice(train, min(n_utt, len(train)), replace=False)
    t0 = time.time()
    hs, ys, losses = [], [], []
    for j, i in enumerate(pick):
        H, y = ear.steps(utts[i][:40])
        hs.extend(H)
        ys.extend(y)
        if len(hs) >= batch:
            tg = np.zeros((len(ys), voc.n), np.float32)
            tg[np.arange(len(ys)), ys] = 1
            losses.append(ear.read.learn(hs, tg, 1.5 if j < len(pick) // 2 else 0.8))
            hs, ys = [], []
            if len(losses) % 200 == 1:
                print(f"  耳 {j:>7}/{len(pick)} ずれ {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f}秒)", flush=True)
    # 目安：学習に使っていない人の文の自然さの下位1/4を、長さごとに
    held = [i for i in range(len(utts)) if test[dlg[i]] and len(utts[i]) > 0]
    pick = rng.choice(held, 4000, replace=False)
    L = np.array([min(len(utts[i]), 40) for i in pick])
    J = np.array([ear.judge(utts[i][:40]) for i in pick])
    bins = np.array([0, 3, 6, 9, 13, 20, 999])
    floors = np.array([np.percentile(J[(L > lo) & (L <= hi)], 25) for lo, hi in zip(bins[:-1], bins[1:])])
    print("長さごとの目安:", dict(zip(bins[1:].tolist(), floors.round(2).tolist())))
    np.savez(OUT, seed=SEED, W=ear.read.W.astype(np.float16), b=ear.read.b, log_freq=ear.log_freq,
             bins=bins, floors=floors)
    print("保存:", OUT)


if __name__ == "__main__":
    main()
