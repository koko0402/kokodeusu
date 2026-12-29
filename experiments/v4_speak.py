"""話す野を、教材の雑談すべて（38万場面）で学び直す → results/v4_speak.npz

    pip install numba
    python experiments/v4_speak.py        # x86 4コアで約45分

計算の中身は v3_stage1.py の話す野（混ぜる層 → 出口の細胞、デルタ則）と同じ。
1回に1,000語ぶんをまとめ、混ぜる層の発火と出口の重みの足し算を numba で並列にして速くしている。
出口の重みは、出口の細胞を64個ずつの組に分けて持つ（組ごとに別のコアで足し算するため）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import BOS, EOS, MimicBrain, Vocab, bag  # noqa: E402
from experiments.v3_stage1 import load_corpus, pairs  # noqa: E402

GROUP = 64


@nb.njit(parallel=True, fastmath=True)
def fire(ptr, ids, vals, post, w, n_h, k):
    """混ぜる層の発火（mimic.Mixer.code と同じ：全体抑制で上位 k 個、発火率は LIF の f-I 曲線）。"""
    B = len(ptr) - 1
    idx = np.full((B, k), -1, np.int32)
    rate = np.zeros((B, k), np.float32)
    for b in nb.prange(B):
        cur = np.zeros(n_h)
        for q in range(ptr[b], ptr[b + 1]):
            for m in range(post.shape[1]):
                cur[post[ids[q], m]] += w[ids[q], m] * vals[q]
        th = np.partition(cur, n_h - k - 1)[n_h - k - 1]
        mx, c = cur.max(), 0
        for j in range(n_h):
            if cur[j] > th and c < k:
                d = np.float32(15.0 + 30.0 * (cur[j] - th) / (mx - th + 1e-9))
                idx[b, c] = j
                rate[b, c] = (1000.0 / (2.0 + 10.0 * np.log(d / (d - 15.0)))) / 200.0 if d > 15 else 0
                c += 1
    return idx, rate


@nb.njit(parallel=True, fastmath=True)
def out(ptr, I, R, WG, b):
    """出口の細胞の発火の割合（割り算の正規化＝softmax）。"""
    nG, _, K = WG.shape
    n = len(ptr) - 1
    Z = np.empty((nG, n, K), np.float32)
    for g in nb.prange(nG):
        W = WG[g]
        for i in range(n):
            z = Z[g, i]
            for j in range(K):
                z[j] = b[g * K + j]
            for q in range(ptr[i], ptr[i + 1]):
                wr, r = W[I[q]], R[q]
                for j in range(K):
                    z[j] += r * wr[j]
    P = np.empty((n, nG * K), np.float32)
    for i in nb.prange(n):
        for g in range(nG):
            for j in range(K):
                P[i, g * K + j] = Z[g, i, j]
        z = P[i]
        m, t = z.max(), np.float32(0)
        for j in range(len(z)):
            z[j] = np.exp(z[j] - m)
            t += z[j]
        z /= t
    return P


@nb.njit(parallel=True, fastmath=True)
def learn(ptr, I, R, E, WG, a):
    """デルタ則：（手本 − 出力）× 入力の発火率。"""
    nG, _, K = WG.shape
    n = len(ptr) - 1
    for g in nb.prange(nG):
        W = WG[g]
        for i in range(n):
            e = E[i, g * K:(g + 1) * K].copy()
            for q in range(ptr[i], ptr[i + 1]):
                wr, r = W[I[q]], R[q] * a
                for j in range(K):
                    wr[j] += r * e[j]


def pack(L):
    return (np.concatenate([[0], np.cumsum([len(i) for i, _ in L])]),
            np.concatenate([i for i, _ in L]).astype(np.int64), np.concatenate([v for _, v in L]).astype(np.float32))


def main(lr=1.5, batch=1024, seed=0, out_path=ROOT / "results" / "v4_speak.npz", limit=None):
    words, utts, dlg, test = load_corpus()
    P = pairs(utts, dlg, ~test)
    voc = Vocab(words)
    V = voc.n
    sp = MimicBrain(voc, seed).speak          # 混ぜる層のつながりは第3版の脳と同じ seed で決まる
    assert V % GROUP == 0
    WG = np.zeros((V // GROUP, sp.n_h, GROUP), np.float32)
    bias = sp.read.b
    rng = np.random.default_rng(seed)
    t0, La, Lb, ys, ls = time.time(), [], [], [], []
    va = np.array([1.0, 0.6], np.float32)
    for j, k in enumerate(rng.permutation(len(P))[:limit]):
        r = P[k]
        sent = utts[r[3]]
        c = voc.content(sent)
        gi, gw = bag(c[rng.random(len(c)) > 0.25], V)   # 中身の一部が抜けても言えるように
        hi, hv = bag(utts[r[0]], V, 0.5)
        ti, tv = np.concatenate([2 * V + gi, 3 * V + hi]), np.concatenate([gw, hv]).astype(np.float32)
        seq = np.concatenate([[BOS, BOS], sent[:40], [EOS]])
        for t in range(2, len(seq)):
            ia = np.array([seq[t - 1], V + seq[t - 2]])
            La.append((ia, va))
            Lb.append((np.concatenate([ia, ti]), np.concatenate([va, tv])))
        ys.extend(seq[2:])
        if len(ys) < batch:
            continue
        A, Ra = fire(*pack(La), sp.mix_a.post, sp.mix_a.w, sp.mix_a.n_h, sp.mix_a.k)
        B, Rb = fire(*pack(Lb), sp.mix_b.post, sp.mix_b.w, sp.mix_b.n_h, sp.mix_b.k)
        I = np.concatenate([A, np.where(B >= 0, B + sp.mix_a.n_h, -1)], 1)
        R = np.concatenate([Ra, Rb], 1)
        m = I >= 0
        ptr = np.concatenate([[0], np.cumsum(m.sum(1))])
        n, y = len(ys), np.array(ys)
        p = out(ptr, I[m], R[m], WG, bias)
        ls.append(float(-np.log(p[np.arange(n), y] + 1e-9).mean()))
        err = -p
        err[np.arange(n), y] += 1
        learn(ptr, I[m], R[m], err, WG, np.float32(lr / n))
        bias += err.sum(0) * (0.1 * lr / n)
        La, Lb, ys = [], [], []
        if len(ls) % 200 == 1:
            print(f"  話す野 {j:>7}/{len(P)} ずれ {np.mean(ls[-50:]):.3f}（{time.time() - t0:.0f}秒）", flush=True)
    np.savez(out_path, W=WG.transpose(1, 0, 2).reshape(sp.n_h, V).astype(np.float16), b=bias)
    print("保存:", out_path)


if __name__ == "__main__":
    main()
