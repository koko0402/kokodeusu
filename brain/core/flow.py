"""第4版：語順と「誰が・何を・どうした」の結びつきを持って、話の流れを覚える回路。

第3版の予想野は、聞いた文を「言葉の集まり」にしてから覚えていた。だから
「犬が猫を追いかけた」と「猫が犬を追いかけた」は、脳の中でまったく同じ形になる。
ここでは文を1語ずつ順に聞き、次の2種類の細胞で受ける。

    語順の細胞      ひとつ前の語（遅れて届くシナプス）と、いまの語（すぐ届くシナプス）が
                    同時に効いたときだけ発火する。「猫→が」と「が→猫」は別の細胞になる。
    結びつきの細胞  「中身の語→つなぎの語」の語順の細胞が発火したまま待っていて（保持）、
                    あとから来た中身の語と重なったときに発火する。
                    （犬が）＋追いかけ、（猫を）＋追いかけ、のように、誰が・何を・どうしたが残る。

どちらの細胞も、最初はでたらめにつながっているだけ。何度も同時に来た組のシナプスが
STDP で強まり、来ない入力のシナプスは弱まるので、よく出る組が自分の細胞を持つようになる。
「が」が主語、のような文法は教えていない。中身の語とつなぎの語の区別は、出てくる回数だけで決まる。

    意味の場        発火した細胞が、場の細胞の活動の形を作る。相手の話から作った形と、
                    人が実際に返した発言の形が近づくように、シナプスを直す。
                    直し方は「手本の活動 − 自分が予想した活動の平均」×「入力の発火」のデルタ則で、
                    層をさかのぼる誤差の計算（誤差逆伝播）は使わない。
"""
from __future__ import annotations

import numpy as np

try:
    import numba as nb
    njit = nb.njit(cache=True)
    HAS_NUMBA = True
except Exception:          # numba がなくても、会話のとき（1文ずつ）は十分動く
    HAS_NUMBA = False

    def njit(f):
        return f

UNK, BOS, EOS = 1, 2, 3


@njit
def _run(xa, xb, post_a, post_b, wa, wb, rows_a, ptr_a, rows_b, ptr_b, n_cell, rate, dep, theta, learn, out):
    """2つの入力が同時に届く細胞を順に動かす。

    樹状突起は2つの入力がそろったときだけ大きな電流を通す（NMDA 型の同時検出, 積で表す）。
    いちばん大きな電流を受けた1つが先に発火し、まわりを抑える（勝者総取り）。
    STDP: 発火の直前に届いていたシナプスを強め、届いていなかったシナプスを弱める。
    """
    drive = np.zeros(n_cell, np.float32)
    stamp = np.full(n_cell, -1, np.int64)
    m = post_a.shape[1]
    for t in range(len(xa)):
        a, b = xa[t], xb[t]
        out[t] = -1
        for q in range(m):
            c = post_a[a, q]
            drive[c] = wa[a, q]
            stamp[c] = t
        best, bi = np.float32(0.0), -1
        for q in range(m):
            c = post_b[b, q]
            if stamp[c] == t:
                v = drive[c] * wb[b, q]
                if v > best:
                    best, bi = v, c
        if bi < 0:
            continue
        if best >= theta:
            out[t] = bi
        if learn:
            for j in range(ptr_a[bi], ptr_a[bi + 1]):
                k = rows_a[j]
                r, q = k // m, k % m
                wa[r, q] += rate * (1.0 - wa[r, q]) if r == a else -dep * wa[r, q]
            for j in range(ptr_b[bi], ptr_b[bi + 1]):
                k = rows_b[j]
                r, q = k // m, k % m
                wb[r, q] += rate * (1.0 - wb[r, q]) if r == b else -dep * wb[r, q]


class PairCells:
    """2つの入力の組に反応する細胞の集まり（語順の細胞・結びつきの細胞の共通の作り）。"""

    def __init__(self, n_a: int, n_b: int, n_cell: int, m: int, rng, rate=0.15, dep=0.03, theta=0.5):
        self.n_a, self.n_b, self.n, self.m = n_a, n_b, n_cell, m
        self.rate, self.dep, self.theta = rate, dep, theta
        self.post_a = self._wire(n_a, rng)
        self.post_b = self._wire(n_b, rng)
        self.wa = rng.uniform(0.3, 0.5, (n_a, m)).astype(np.float32)
        self.wb = rng.uniform(0.3, 0.5, (n_b, m)).astype(np.float32)
        self._index()

    def _wire(self, n_in, rng):
        # 1本の入力の行き先が重ならないよう、細胞を m 区画に分けて1つずつ選ぶ
        lo = (np.arange(self.m) * self.n) // self.m
        hi = ((np.arange(self.m) + 1) * self.n) // self.m
        return (lo + (rng.random((n_in, self.m)) * (hi - lo)).astype(np.int64)).astype(np.int32)

    def _index(self):
        def rev(post):
            f = post.ravel()
            o = np.argsort(f, kind="stable")
            return o.astype(np.int64), np.searchsorted(f[o], np.arange(self.n + 1)).astype(np.int64)
        self.rows_a, self.ptr_a = rev(self.post_a)
        self.rows_b, self.ptr_b = rev(self.post_b)

    def run(self, a, b, learn=False) -> np.ndarray:
        """組を順に聞かせ、発火した細胞の番号（発火しなければ −1）を返す。"""
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        out = np.full(len(a), -1, np.int64)
        if len(a):
            _run(a, b, self.post_a, self.post_b, self.wa, self.wb, self.rows_a, self.ptr_a,
                 self.rows_b, self.ptr_b, self.n, self.rate, self.dep, self.theta, learn, out)
        return out


@njit
def _hold(flat, sent, pair, n_func, n_hold, ev_h, ev_w, ev_s):
    """「中身の語→つなぎの語」の細胞を n_hold 個まで保持し、あとの中身の語と組にする。"""
    held = np.full(n_hold, -1, np.int64)
    n, cur = 0, -1
    for t in range(len(flat)):
        if sent[t] != cur:
            cur = sent[t]
            held[:] = -1
        w = flat[t]
        if w >= n_func:
            for h in held:
                if h >= 0:
                    ev_h[n], ev_w[n], ev_s[n] = h, w, cur
                    n += 1
        elif t > 0 and sent[t - 1] == cur and flat[t - 1] >= n_func and w > EOS and pair[t] >= 0:
            for j in range(n_hold - 1):
                held[j] = held[j + 1]
            held[n_hold - 1] = pair[t]
    return n


class FlowCells:
    """文を順に聞いて、語・語順・結びつきの細胞の発火に直す。"""

    def __init__(self, V: int, n_func: int = 120, seed: int = 0, n_order=40000, n_bind=40000,
                 m_order=400, m_bind=400, order=True, bind=True):
        rng = np.random.default_rng(seed + 1000)
        self.V, self.n_func, self.seed = V, n_func, seed
        self.use_order, self.use_bind = order, bind
        self.order = PairCells(V, V, n_order, m_order, rng)
        self.bind = PairCells(n_order, V, n_bind, m_bind, rng)
        self.n = V + n_order + n_bind

    def _events(self, utts):
        lens = np.array([len(u) for u in utts], np.int64)
        flat = np.empty(lens.sum() + 2 * len(utts), np.int64)
        sent = np.repeat(np.arange(len(utts)), lens + 2)
        st = np.concatenate([[0], np.cumsum(lens + 2)])
        flat[st[:-1]] = BOS
        flat[st[1:] - 1] = EOS
        inner = np.ones(len(flat), bool)
        inner[st[:-1]] = False
        inner[st[1:] - 1] = False
        if lens.sum():
            flat[inner] = np.concatenate([np.asarray(u, np.int64) for u in utts])
        return flat, sent

    def hear(self, utts, learn=False):
        """発言の並び → (発言ごとの区切り, 発火した細胞)。learn なら聞きながら STDP で育つ。"""
        flat, sent = self._events(utts)
        ok = (sent[1:] == sent[:-1]) & (flat[1:] != UNK) & (flat[:-1] != UNK)
        t = np.where(ok)[0]
        pair = np.full(len(flat), -1, np.int64)
        pair[t + 1] = self.order.run(flat[t], flat[t + 1], learn)
        size = 3 * len(flat)
        eh, ew, es = np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size, np.int64)
        n = _hold(flat, sent, pair, self.n_func, 3, eh, ew, es)
        eh, ew, es = eh[:n], ew[:n], es[:n]
        bound = self.bind.run(eh, ew, learn)
        K, S = [flat[flat > UNK]], [sent[flat > UNK]]
        if self.use_order:
            g = pair >= 0
            K.append(self.V + pair[g])
            S.append(sent[g])
        if self.use_bind:
            g = bound >= 0
            K.append(self.V + self.order.n + bound[g])
            S.append(es[g])
        K, S = np.concatenate(K), np.concatenate(S)
        o = np.argsort(S, kind="stable")
        return np.searchsorted(S[o], np.arange(len(utts) + 1)), K[o]

    def state(self):
        return {"o_wa": self.order.wa.astype(np.float16), "o_wb": self.order.wb.astype(np.float16),
                "b_wa": self.bind.wa.astype(np.float16), "b_wb": self.bind.wb.astype(np.float16)}

    def load_state(self, z):
        self.order.wa[:], self.order.wb[:] = z["o_wa"], z["o_wb"]
        self.bind.wa[:], self.bind.wb[:] = z["b_wa"], z["b_wb"]


class FlowField:
    """意味の場。相手の話（聞いた・自分・その前）と返事を、同じ場の活動の形に直す。

    学び方：場面のまとまりを思い返し、相手の話の形が、本当の返事の形に近づき、
    同じときに思い返したほかの返事の形からは離れるようにシナプスを直す。
    よく使われたシナプスほど変わりにくくなる（メタ可塑性）。
    シナプスはときどき伝達に失敗する（fail）。丸暗記を防ぐ。
    """
    GAIN = (1.0, 0.55, 0.35)

    def __init__(self, n_in: int, d=256, seed=0, temp=0.07, inner=1.0):
        import torch
        self.T = torch
        g = torch.Generator().manual_seed(seed)
        self.n_in, self.d, self.temp, self.seed, self.inner = n_in, d, temp, seed, inner
        self.E = [torch.randn(n_in, d, generator=g) * 0.02 for _ in range(4)]    # 聞いた・自分・その前・返事
        self.use = [torch.full((n_in,), 1e-6) for _ in range(4)]

    def _bag(self, cells, ids, fail=0.0, rng=None):
        ptr, K = cells
        ids = np.asarray(ids, np.int64)
        n = np.where(ids >= 0, ptr[ids + 1] - ptr[ids], 0)
        if n.sum() == 0:
            return None
        start = np.where(ids >= 0, ptr[ids], 0)
        own = np.repeat(np.arange(len(ids)), n)
        idx = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(start, n)
        if fail > 0:
            k = rng.random(len(idx)) > fail
            own, idx = own[k], idx[k]
            n = np.bincount(own, minlength=len(ids))
        T = self.T
        return (T.from_numpy(K[idx]), T.from_numpy(np.cumsum(n) - n), T.from_numpy(own),
                T.from_numpy((1.0 / np.sqrt(np.maximum(n, 1))).astype(np.float32)))

    def _sum(self, g, bag, B):
        if bag is None:
            return self.T.zeros(B, self.d)
        k, off, _, w = bag
        return self.T.nn.functional.embedding_bag(k, self.E[g], off, mode="sum") * w[:, None]

    def _unit(self, x):
        n = x.norm(dim=1, keepdim=True) + 1e-6      # 場全体の抑制：活動の合計をそろえる
        return x / n, n

    def context(self, cells, rows, fail=0.0, rng=None):
        bags = [self._bag(cells, rows[:, g], fail, rng) for g in range(3)]
        x = sum(self._sum(g, b, len(rows)) * self.GAIN[g] for g, b in enumerate(bags))
        h, n = self._unit(x)
        return h, n, bags

    def reply(self, cells, ids, fail=0.0, rng=None):
        bag = self._bag(cells, ids, fail, rng)
        y, n = self._unit(self._sum(3, bag, len(ids)))
        return y, n, bag

    def _plastic(self, g, bag, delta, lr):
        if bag is None:
            return
        k, _, own, w = bag
        G = (delta * w[:, None])[own]
        self.use[g].index_add_(0, k, (G ** 2).mean(1))
        self.E[g].index_add_(0, k, G * (lr / self.use[g][k].sqrt())[:, None])

    def learn(self, cells, rows, lr, fail=0.3, rng=None, talk=None, band=None) -> float:
        """talk: 各場面がどの会話のものか。渡すと、同じ会話の中のほかの返事とも別に比べる（重み inner）。
        band: (lo, hi)。その場面の外れ具合がまとまりの中で lo〜hi の順位にあるときだけ学ぶ
        （当たり前すぎる場面と、外れすぎて直せない場面を捨てる）。"""
        T = self.T
        h, nh, bags = self.context(cells, rows, fail, rng)
        y, ny, br = self.reply(cells, rows[:, 3], fail, rng)
        z = h @ y.T / self.temp
        p, q = T.softmax(z, 1), T.softmax(z, 0)
        D = 2 * T.eye(len(rows)) - p - q
        if talk is not None and self.inner > 0:     # 会話の雰囲気や話し方では見分けられない相手と比べる
            t = T.from_numpy(np.asarray(talk))
            zi = z.masked_fill(t[:, None] != t[None, :], -1e9)
            D = D + self.inner * (2 * T.eye(len(rows)) - T.softmax(zi, 1) - T.softmax(zi, 0))
        D = D / self.temp
        if band is not None:
            r = T.argsort(T.argsort(-p.diag())).float() / len(rows)   # 0 = いちばん当たっている
            D = D * ((r >= band[0]) & (r < band[1])).float()[:, None]
        dh, dy = D @ y, D.T @ h                     # 手本の活動 − 予想した活動の平均
        dh = (dh - (dh * h).sum(1, keepdim=True) * h) / nh
        dy = (dy - (dy * y).sum(1, keepdim=True) * y) / ny
        for g, b in enumerate(bags):
            self._plastic(g, b, dh * self.GAIN[g], lr)
        self._plastic(3, br, dy, lr)
        return float(-T.log(p.diag() + 1e-9).mean())

    def learn_fake(self, cells, rows, fake_cells, fake_ids, lr, fail=0.3, rng=None) -> float:
        """自分で組み立てた文を見分ける学び。相手の話の形を本当の返事に近づけ、
        自分が組み立てた文（fake_ids、fake_cells の番号）からは離す。
        夢と現実を見分けるように、自分の中から出た文は「聞いた本物」と別のものとして覚える。"""
        T = self.T
        h, nh, bags = self.context(cells, rows, fail, rng)
        y, ny, br = self.reply(cells, rows[:, 3], fail, rng)
        f, nf, bf = self.reply(fake_cells, fake_ids, fail, rng)
        B = len(rows)
        z = T.cat([h @ y.T, h @ f.T], 1) / self.temp
        p = T.softmax(z, 1)
        Dy = (T.eye(B) - p[:, :B]) / self.temp
        Df = -p[:, B:] / self.temp
        dh = Dy @ y + Df @ f
        dy, df = Dy.T @ h, Df.T @ h
        dh = (dh - (dh * h).sum(1, keepdim=True) * h) / nh
        dy = (dy - (dy * y).sum(1, keepdim=True) * y) / ny
        df = (df - (df * f).sum(1, keepdim=True) * f) / nf
        for g, b in enumerate(bags):
            self._plastic(g, b, dh * self.GAIN[g], lr)
        self._plastic(3, br, dy, lr)
        self._plastic(3, bf, df, lr)
        return float(-T.log(p[:, :B].diag() + 1e-9).mean())

    def state(self):
        return {"E": np.stack([e.numpy().astype(np.float16) for e in self.E])}

    def load_state(self, z):
        for e, s in zip(self.E, z["E"]):
            e.copy_(self.T.from_numpy(s.astype(np.float32)))
