"""第3版・1段目：実際の雑談を読ませて、真似だけで日常会話を覚えさせる。

    python experiments/v3_corpus.py           # 先に教材を作る
    python experiments/v3_stage1.py           # 学習 → results/v3_stage1.npz
    python experiments/v3_stage1.py --quick   # 教材の一部だけで動作確認
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import MimicBrain, Vocab, bag  # noqa: E402

CORPUS = ROOT / "results" / "v3_corpus.npz"
MODEL = ROOT / "results" / "v3_stage1.npz"


def load_corpus(path=CORPUS):
    z = np.load(path)
    utts = np.split(z["flat"].astype(np.int64), np.cumsum(z["lens"])[:-1])
    return [str(w) for w in z["words"]], utts, z["dlg"], z["test_dlg"]


def pairs(utts, dlg, keep):
    """(聞いた, 直前の自分, その前の相手, 返事) の番号。会話の始まりをまたがない。"""
    out = []
    for t in range(1, len(utts)):
        if dlg[t] != dlg[t - 1] or not keep[dlg[t]]:
            continue
        mine = t - 2 if t >= 2 and dlg[t - 2] == dlg[t] else -1
        before = t - 3 if t >= 3 and dlg[t - 3] == dlg[t] else -1
        out.append((t - 1, mine, before, t))
    return np.array(out, np.int64)


def ctx(utts, row):
    h, m, b, _ = row
    return utts[h], (utts[m] if m >= 0 else None), (utts[b] if b >= 0 else None)


def train(brain: MimicBrain, utts, P, epochs_pred=2, epochs_speak=1, batch=512, seed=0, log=print):
    rng = np.random.default_rng(seed)
    voc = brain.voc
    V = voc.n
    t0 = time.time()
    # 1) 予想野：次に来る中身の語を当てる
    for ep in range(epochs_pred):
        order = rng.permutation(len(P))
        lr = 2.0 if ep == 0 else 1.0
        losses = []
        for s in range(0, len(order), batch):
            rows = P[order[s:s + batch]]
            hs, tg = [], np.zeros((len(rows), V), np.float32)
            for b, r in enumerate(rows):
                hs.append(brain.pred.code(*ctx(utts, r)))
                c = voc.content(utts[r[3]])
                if len(c):
                    tg[b, c] = 1.0 / len(c)
                else:
                    tg[b, 3] = 1.0
            losses.append(brain.pred.read.learn(hs, tg, lr))
            if (s // batch) % 200 == 0:
                log(f"  予想野 {ep + 1}周目 {s:>7}/{len(order)} ずれ {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f}秒)")
    # 2) 記憶：場面の発火の形と、そのとき人が返した言葉をしまう
    brain.utts = utts
    for r in P:
        a, _ = brain.pred.code(*ctx(utts, r))
        brain.mem.store(a, int(r[3]))
    log(f"  記憶 {len(P)} 場面 ({time.time() - t0:.0f}秒)")
    # 3) 話す野：言いたい中身から1語ずつ組み立てる
    for ep in range(epochs_speak):
        order = rng.permutation(len(P))
        lr = 1.5 if ep == 0 else 0.7
        hs, ys, losses, n = [], [], [], 0
        for j, k in enumerate(order):
            r = P[k]
            sent = utts[r[3]]
            c = voc.content(sent)
            keep = c[rng.random(len(c)) > 0.25]           # 中身の一部が抜けても言えるように
            gi, gw = bag(keep, V)
            H, y = brain.speak.steps(sent[:40], gi, gw, utts[r[0]])
            hs.extend(H)
            ys.extend(y)
            if len(hs) >= batch * 2:
                tg = np.zeros((len(ys), V), np.float32)
                tg[np.arange(len(ys)), ys] = 1
                losses.append(brain.speak.read.learn(hs, tg, lr))
                n += len(ys)
                hs, ys = [], []
                if len(losses) % 100 == 1:
                    log(f"  話す野 {ep + 1}周目 {j:>7}/{len(order)} ずれ {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f}秒)")
    return brain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODEL))
    a = ap.parse_args()
    words, utts, dlg, test = load_corpus()
    P = pairs(utts, dlg, ~test)
    if a.quick:
        P = P[np.random.default_rng(0).permutation(len(P))[:20000]]
    print(f"手本の場面 {len(P)}")
    brain = MimicBrain(Vocab(words), a.seed)
    train(brain, utts, P, seed=a.seed)
    brain.save(a.out)
    print("保存:", a.out)


if __name__ == "__main__":
    main()
