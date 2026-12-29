"""残響の層（再帰リザバー）：文を1語ずつ聞き、前の語の活動が層の中で響き残る。

第4版の語順の細胞は「ひとつ前の語＋いまの語」しか見ない。ここでは細胞どうしを
ランダムにつなぎ（学ばない・固定）、いま発火した細胞が次の瞬間に別の細胞を押す。
膜電位はもれながら残るので、2語前・3語前の活動も少しずつ効く。
各瞬間に発火するのは膜電位の高い上位 k 個だけ（全体抑制）。発火した細胞は0に戻る（不応）。

同じ語でも、それまでに何を聞いたかで発火する細胞が変わるので、
発火した細胞の番号そのものが「この語を、この流れの中で聞いた」という印になる。
"""
from __future__ import annotations

import numpy as np

try:
    import numba as nb
    njit = nb.njit(cache=True)
except Exception:
    def njit(f):
        return f


@njit
def _run(flat, starts, ends, w_in, rec, w_rec, N, k, leak, out, out_n):
    v = np.zeros(N, np.float32)
    flag = np.zeros(N, np.bool_)
    cand = np.empty(N, np.int64)
    prev = np.empty(k, np.int64)
    n_out = 0
    fan_in = w_in.shape[1]
    fan_rec = rec.shape[1]
    for s in range(len(starts)):
        # 発言ごとに静かな状態から聞き始める
        nc = 0
        n_prev = 0
        for t in range(starts[s], ends[s]):
            # もれ
            j = 0
            for i in range(nc):
                c = cand[i]
                v[c] *= leak
                if v[c] > 0.05:
                    cand[j] = c
                    j += 1
                else:
                    v[c] = 0.0
                    flag[c] = False
            nc = j
            # いまの語の入力
            w = flat[t]
            for q in range(fan_in):
                c = w_in[w, q]
                if not flag[c]:
                    flag[c] = True
                    cand[nc] = c
                    nc += 1
                v[c] += 1.0
            # 前の瞬間に発火した細胞からの入力
            for p in range(n_prev):
                a = prev[p]
                for q in range(fan_rec):
                    c = rec[a, q]
                    if not flag[c]:
                        flag[c] = True
                        cand[nc] = c
                        nc += 1
                    v[c] += w_rec[a, q]
            # 上位 k 個が発火
            kk = min(k, nc)
            vals = np.empty(nc, np.float32)
            for i in range(nc):
                vals[i] = -v[cand[i]]
            o = np.argsort(vals)
            n_prev = 0
            for i in range(kk):
                c = cand[o[i]]
                prev[n_prev] = c
                n_prev += 1
                out[n_out] = c
                n_out += 1
            for i in range(kk):
                v[prev[i]] = 0.0
        out_n[s] = n_out
        for i in range(nc):
            v[cand[i]] = 0.0
            flag[cand[i]] = False
    return n_out


class Reservoir:
    def __init__(self, V: int, N=20000, k=24, fan_in=40, fan_rec=20, g_rec=0.8, leak=0.6, seed=0):
        rng = np.random.default_rng(seed + 2000)
        self.V, self.N, self.k, self.leak = V, N, k, leak
        self.w_in = rng.integers(0, N, (V, fan_in)).astype(np.int64)
        self.rec = rng.integers(0, N, (N, fan_rec)).astype(np.int64)
        self.w_rec = (rng.uniform(0.2, 1.0, (N, fan_rec)) * g_rec).astype(np.float32)

    def hear(self, utts):
        """発言の並び → (発言ごとの区切り, 発火した細胞の番号)。FlowCells.hear と同じ形。"""
        lens = np.array([len(u) for u in utts], np.int64)
        flat = np.concatenate([np.asarray(u, np.int64) for u in utts]) if lens.sum() else np.zeros(0, np.int64)
        ends = np.cumsum(lens)
        starts = ends - lens
        out = np.empty(int(lens.sum()) * self.k + 1, np.int64)
        out_n = np.zeros(len(utts), np.int64)
        n = _run(flat, starts, ends, self.w_in, self.rec, self.w_rec, self.N, self.k, self.leak, out, out_n)
        return np.concatenate([[0], out_n]), out[:n]


def join(a, b, offset):
    """2つの発火（区切り, 番号）を発言ごとにつなぐ。b の番号は offset だけずらす。"""
    pa, ka = a
    pb, kb = b
    n = len(pa) - 1
    la, lb = np.diff(pa), np.diff(pb)
    ptr = np.concatenate([[0], np.cumsum(la + lb)])
    K = np.empty(ptr[-1], np.int64)
    own_a = np.repeat(np.arange(n), la)
    own_b = np.repeat(np.arange(n), lb)
    K[ptr[own_a] + np.arange(len(ka)) - pa[own_a]] = ka
    K[ptr[own_b] + la[own_b] + np.arange(len(kb)) - pb[own_b]] = kb + offset
    return ptr, K
