"""考える回路：入力がないあいだに自分の記憶を見比べ、先を思い浮かべ、言うこと・聞くことを自分で選ぶ。

    （入力なし）
    出来事の細胞が自然に燃える ─→ その中の1語だけを頭の中で言ってみる ─→ 同じ語を含む別の出来事を思い出す
         ↑                                                              │
         │      2つの出来事の「その次」がどれだけ同じだったか ─→ その語の細胞の効き（gain）を上げ下げ
         └────────────────────────────────────────────────────────────┘
    → 「誰が」は先を決めず、「傘を忘れ」は先を決める、ということを、教わらずに見つける。

    先を思い浮かべる（foresee）
    いまの出来事 ─(効きつきの手がかり)→ 似た昔の出来事 ─→ その次に起きたこと ─(人の置きかえ)→ 思い浮かんだ先
    これを何度かくり返し、答えがそろえば「わかる」、割れる・思い出せないなら「知らない」。
    思い浮かんだ先を、もういちど手がかりにすれば、2つ先・3つ先まで考えられる。

発火（LIF 1ミリ秒刻み）で計算するのは、語を聞く・覚える・出来事を呼び出す・語を読み出す・文を言うところ。
2つの出来事の見比べ（同じ細胞がどれだけ燃えたか）と効きの更新は、発火した細胞の数を数えて計算する。
記憶が変わらないあいだ、同じ出来事の読み出しは1回だけ計算して使い回す（結果は同じで、速くするため）。
"""
from __future__ import annotations

import numpy as np

from .events import EventMemory
from .grammar import GrammarSpeaker


class Thinker:
    def __init__(self, content, func, seed=0, n_real=2900, n_hyp=1500, lr_gain=0.2, subst=True, theta=0.65,
                 votes=5, plastic=True, timing=True, separate=True,
                 revise_all=False, prune=0.0, drive="気になる"):
        """n_real: 見聞きしたことの細胞。n_hyp: 自分で考えたこと（仮説）の細胞。
        対照：plastic=False 考えても仮説の結合を変えない／timing=False 発火数はそのまま、時刻の関係だけ崩してSTDP／
        separate=False 考えたことと見たことを区別せず、どちらも証拠として使う。"""
        # prune>0：外れた予想の結合をその場で弱める。drive：話題の選び方（気になる／進み／でたらめ）
        self.prune, self.drive, self.prune_random = prune, drive, False
        self.worth_random = False
        self._used_links: list = []
        n_event = n_real + n_hyp
        self.plastic, self.timing, self.separate, self.revise_all = plastic, timing, separate, revise_all
        self.rng = np.random.default_rng(seed + 909)
        self.func, self.fset = list(func), set(func)
        self.mem = EventMemory(content, func, seed=seed, n_event=n_event)
        self.gram = GrammarSpeaker(func, seed=seed)
        ne = self.mem.ne
        self.nxt = np.zeros((ne, ne), np.float32)      # 出来事 → 次に起きた出来事（1回で結ぶ）
        self.e2e = np.zeros((ne, ne), np.float32)      # 同じ出来事の細胞どうし（1回で結ぶ）
        self.gain = np.full(self.mem.np_, 0.5, np.float32)   # 結びつきの細胞の効き。考えることで変わる
        self.tired = np.zeros(ne, np.float32)          # 思い出したばかりの出来事は出にくい
        self.used = np.zeros(ne, bool)
        self.real = np.arange(ne) < n_real
        self.block = np.zeros(ne, bool)                # 試験のときだけ、指定した出来事の細胞を発火させない
        self.hyp = np.zeros((ne, ne), np.float32)      # 出来事 → 自分で考えた「その先」。考えているときの発火のSTDPだけで変わる
        self.fresh = np.zeros(ne, np.float32)          # 気になり具合：新しい・予想と違った出来事ほど浮かびやすい
        self.wonder = np.zeros(self.mem.np_, np.float32)     # 先が分からなかった語にたまる「聞きたい」
        self.gaps: list = []
        self.ended = np.zeros(self.mem.np_, np.float32)      # 「そのあとは何もない」と教わった語。もう聞かない
        self.bored = np.zeros(ne, np.float32)          # 飽き：考えたばかりの話題は浮かびにくい
        self.lr_gain, self.subst, self.theta, self.votes = lr_gain, subst, theta, votes
        self.worth = np.full(self.mem.np_, 0.5, np.float32)  # その語について考えると、どれくらい新しいことが分かるか
        self.prev_ev = None
        self.roles: list[str] = []
        self.last_role: dict[str, dict[str, float]] = {}     # 話し方 → いつも最後に来る役（まし／そう／たら）
        self._cells, self._msg = {}, {}
        self._tot = None

    # ---- 聞く ----
    def hear(self, toks, new_scene=False):
        if new_scene:
            self.prev_ev = None
        ev = self._store(toks, self.real)
        self.e2e[np.ix_(ev, ev)] = 1.0
        self.used[ev] = True
        if self.prev_ev is not None:
            self.nxt[np.ix_(self.prev_ev, ev)] = 1.0
        self.prev_ev = ev
        self.fresh[ev] = 1.0
        self._msg.clear()
        self.learn_style(toks, "話す")
        return ev

    def _store(self, toks, pool):
        """出来事を1回で覚える。pool の中の細胞だけを使う。"""
        m = self.mem
        off = ~pool | (self.used & ~self.real)          # 使用中の仮説の細胞は上書きしない
        m.tired = m.tired + np.where(off, 99.0, 0.0)
        m.listen(list(toks))
        m.tired = np.where(off, m.tired - 99.0 * 0.98, m.tired)
        ev = np.sort(m.last)
        self._tot = None
        self.e2e[np.ix_(ev, ev)] = 1.0
        self.used[ev] = True
        return ev

    def sleep(self, f=0.3):
        """夜。見聞きした記憶は薄れるので、新しい経験のほうが思い出しやすくなる。仮説も、確かめられなければ少しずつ薄れる。"""
        self.mem.fade(f)
        self._tot = None
        self.hyp *= 0.9
        self.prev_ev = None
        self._msg.clear()

    def learn_style(self, toks, ctx):
        """話し方（話す・予想・聞く）ごとの文の形を、聞いた文から覚える。"""
        self.gram.learn(toks, ctx)
        _, pairs = GrammarSpeaker.parse(toks, self.fset)
        for _, f in pairs:
            if f not in self.roles and ctx == "話す":
                self.roles.append(f)
        d = self.last_role.setdefault(ctx, {})
        f = pairs[-1][1]
        d[f] = d.get(f, 0.0) + 0.2 * (1 - d.get(f, 0.0))

    # ---- 細胞の読み書き ----
    def cells(self, pair):
        """「語＋つなぎの語」を頭の中で言ったときに燃える結びつきの細胞。"""
        if pair not in self._cells:
            self._cells[pair] = self.mem._read(list(pair), False) > 0
        return self._cells[pair]

    def cells_of(self, msg):
        out = np.zeros(self.mem.np_, bool)
        for p in msg:
            out |= self.cells(p)
        return out

    def read(self, ev, rel=0.3, absmin=6):
        """出来事の細胞の組から、役ごとに語を読み出す。"""
        key = ev.tobytes()
        if key not in self._msg:
            ed = np.zeros(self.mem.ne)
            ed[ev] = 24.0
            none = np.zeros(self.mem.np_, bool)
            said = {}
            for f in self.roles:
                s = self.mem.readout(ed, none, f)
                if s.max() > 0:
                    said[f] = (self.mem.names[int(np.argmax(s))], float(s.max()))
            top = max([v for _, v in said.values()], default=0)
            best = {}
            for f, (w, v) in said.items():
                if v >= max(absmin, rel * top) and (w not in best or v > best[w][1]):
                    best[w] = (f, v)
            self._msg[key] = tuple((w, f) for w, (f, v) in best.items())
        return self._msg[key]

    def _settle(self, d, noise=0.15, pool=None):
        """出来事の細胞の競争：手がかりの電流＋ゆらぎ−疲れ から、結びついた1つの組が残る。"""
        k = self.mem.k_event
        ok = self.used & ~self.block & (pool if pool is not None else (self.real if self.separate else True))
        d = np.asarray(d, np.float32)
        d = d / (d.max() + 1e-9) + noise * self.rng.standard_normal(d.size, np.float32) * self.used - self.tired
        d[~ok] = -9
        # 1つの組の細胞は同じ手がかりを受けるので、組の仲間からの電流を足すと、そろった組だけが残る
        d = d + self.e2e @ np.maximum(d, 0) / k
        x = np.argpartition(-d, k)[:k]
        for _ in range(3):
            s = self.e2e[x].sum(0) / k + 0.2 * d
            s[~ok] = -9
            x = np.argpartition(-s, k)[:k]
        return np.sort(x)

    def _recall_in(self, cue, pool):
        return self.recall(cue, pool) if (self.used & pool).any() else None

    def recall(self, cue, pool=None):
        """手がかりの細胞（bool）から、出来事の細胞の組を1つ思い出す。"""
        m = self.mem
        m.pair.reset()
        de = np.zeros(m.ne)
        g2 = self.gain ** 3
        for _ in range(40):
            sp = m.pair.step(np.where(cue, 22.0, 0.0))
            i = np.flatnonzero(sp)
            if i.size:
                de = 0.8 * de + g2[i] @ m.p2e.w[i]
            else:
                de = 0.8 * de
        # 受け取る結合の合計で割り引く：薄れた古い記憶も、手がかりによく合えば、合わない新しい記憶に勝てる
        if self._tot is None:
            self._tot = (m.p2e.w.sum(0) + 1e-3) ** 0.5
        return self._settle(de / self._tot, pool=pool) if de.max() > 0 else None

    def follow(self, ev, back=False):
        d = self.nxt[:, ev].sum(1) if back else self.nxt[ev].sum(0)
        k = self.mem.k_event
        if d.max() < 0.3 * k * self.nxt.max():
            return None
        x = np.sort(np.argpartition(-d, k)[:k])
        return None if self.block[x].mean() > 0.5 else x

    def follow_hyp(self, ev, floor=0.05):
        """自分で考えた「その先」をたどる。"""
        k = self.mem.k_event
        d = self.hyp[ev].sum(0) / k
        d = self.e2e @ d / k                            # 同じ仮説の細胞どうしで助け合う
        x = np.sort(np.argpartition(-d, k)[:k])
        return (None, 0.0) if d[x].mean() < floor else (x, float(d[x].mean()))

    def _tire(self, ev, a=2.0):
        self.tired[ev] = np.maximum(self.tired[ev], a)

    # ---- 入力なしで考える ----
    def compare(self, n, shuffle=False):
        """自然に浮かんだ出来事を、別の出来事と見比べる。n 回。shuffle=True は対照（無関係な「次」と見比べる）。"""
        log = []
        for _ in range(n):
            self.tired *= 0.7
            ev = self._settle(self.rng.random(self.mem.ne), 0.3)
            self._tire(ev)
            nx = self.follow(ev)
            msg = self.read(ev)
            if nx is None or not msg:
                continue
            p = msg[int(self.rng.integers(len(msg)))]          # 1語だけ頭の中で言ってみる
            other = self.recall(self.cells(p))
            if other is None or p not in self.read(other):
                continue
            ox = self.follow(other)
            if shuffle:
                ox = None
                while ox is None:
                    ox = self.follow(self._settle(self.rng.random(self.mem.ne), 0.3))
            if ox is None:
                continue
            a, b = self.cells_of(self.read(nx)), self.cells_of(self.read(ox))
            g2 = self.gain ** 3
            same = float(g2[a & b].sum() / (g2[a | b].sum() + 1e-9))   # 同じ細胞が燃えた割合
            c = self.cells(p)
            self.gain[c] += self.lr_gain * (same - self.gain[c])
            log.append((p, msg, self.read(other), same))
        return log

    # ---- 先を思い浮かべる ----
    def imagine_once(self, msg, back=False):
        """似た昔の出来事を1つ思い出し、その次（back なら前）を、いまの人に置きかえて思い浮かべる。(先, 手がかりの合い方)"""
        cue = self.cells_of(msg)
        for _ in range(12):
            ev = self.recall(cue)
            if ev is None:
                return None, 0.0
            self._tire(ev, 0.6)
            nx = self.follow(ev, back)
            if nx is None:
                self._tire(ev, 2.0)
                continue
            old = self.read(ev)
            hit = cue & self.cells_of(old)
            self._used_links.append((ev, nx))
            match = float((self.gain[hit] ** 3).sum() / ((self.gain[cue] ** 3).sum() + 1e-9))
            of = {f: w for w, f in old}
            swap = {of[f]: w for w, f in msg if f in of and of[f] != w} if self.subst else {}
            return tuple((swap.get(w, w), f) for w, f in self.read(nx)), match
        return None, 0.0

    def foresee(self, msg, back=False, votes=None):
        """何度か思い浮かべて、答えのそろい方で「わかる／知らない」を決める。{msg, sure, votes}"""
        self.tired[:] = 0
        got, valid = {}, 0
        for _ in range(votes or self.votes):
            m, s = self.imagine_once(msg, back)
            if m and s >= self.theta:
                valid += 1
                k = tuple(sorted(m))
                got.setdefault(k, [m, 0.0])[1] += s
        if not got:
            return {"msg": None, "sure": 0.0, "n": 0}
        m, s = max(got.values(), key=lambda x: x[1])
        return {"msg": m, "sure": s / max(valid, 2), "n": len(got)}

    def chain(self, msg, depth):
        out = []
        for _ in range(depth):
            r = self.foresee(msg)
            out.append(r)
            if r["msg"] is None:
                break
            msg = r["msg"]
        return out

    # ---- 自分で考えて、仮説として覚える ----
    def _replay(self, groups, known=(), ms=30):
        """出来事の細胞の組を順に燃やし（LIF）、そのときの発火の順番だけで仮説の結合を変える（STDP）。"""
        e = self.mem.event
        e.reset()
        ras = np.zeros((ms * len(groups), self.mem.ne), bool)
        for g, ev in enumerate(groups):
            d = np.zeros(self.mem.ne)
            d[ev] = 24.0
            e.reset()
            for t in range(ms):
                ras[g * ms + t] = e.step(d)
        idx = np.unique(np.concatenate(groups))
        skip = np.zeros(self.mem.ne, bool)              # もう予想できているつながり（すぐ次）は、驚きがないので学ばない
        for ev in known:
            skip[ev] = True
        r = ras[:, idx]
        if not self.timing:                             # 対照：細胞ごとの発火数は同じまま、時刻をばらばらにする
            r = np.stack([self.rng.permutation(r[:, j]) for j in range(r.shape[1])], 1)
        x = np.zeros(len(idx), np.float32)
        dw = np.zeros((len(idx), len(idx)), np.float32)
        for row in r:
            x *= np.exp(-1 / 40.0)
            dw += np.outer(x, row) - 1.05 * np.outer(row, x)     # 前→後は強め、後→前は弱める
            x += row
        if self.plastic:
            q = np.ix_(idx, idx)
            tgt = ~self.real[idx]                       # 仮説の細胞へ向かう結合だけが変わる（見た記憶は書きかえない）
            self.hyp[q] = np.clip(self.hyp[q] + 0.1 * dw * tgt[None, :] * ~skip[idx][:, None], -1, 1)

    def ponder(self, depth=3):
        """入力なしで1つ考える。話題は気になり具合とゆらぎで決まる。わけを1つさかのぼり、そこから先へ、分からなくなるまで進む。"""
        self.tired[:] = 0
        topic = self._settle(self._topic_drive() + 0.4 * self.rng.random(self.mem.ne) - self.bored, 0.1, self.real)
        self.bored *= 0.97
        self.bored[topic] += 0.5
        self.fresh[topic] *= 0.3
        msg = self.read(topic)
        rec = {"話題": msg, "先": [], "分からない": None, "仮説": None, "取り下げ": None}
        if not msg:
            return rec
        start = topic
        near = self.recall(self.cells_of(msg))
        back = self.follow(near, True) if near is not None and self._match(msg, self.read(near)) >= self.theta else None
        if back is not None and self.real[back].mean() > 0.5:
            start = back
        cur = self.read(start)
        rec["はじまり"] = cur
        if self.drive == "進み":
            before = self.two_ahead(cur)
            self._ponder_from(rec, start, cur, depth)
            self._learn_worth(msg, cur, 1.0 if before is None and rec["仮説"] is not None else 0.0)
            return rec
        return self._ponder_from(rec, start, cur, depth)

    def _topic_drive(self):
        """どの出来事が浮かびやすいか。「進み」では、考えて新しいことが分かった語を含む出来事ほど浮かびやすい。"""
        if self.drive == "気になる":
            return 0.6 * self.fresh
        if self.drive == "でたらめ":
            return 0.0
        w, g = self.mem.p2e.w, self.gain ** 3
        return 0.6 * ((g * self.worth) @ w) / (g @ w + 1e-6)

    def _learn_worth(self, topic, start, progress):
        """考えた結果の「進み」と予想の差（ドーパミンにあたる）で、その語について考える価値を変える。"""
        if self.worth_random:                           # 対照：進みの量は同じで、話題とは無関係に届く
            self._prog = getattr(self, "_prog", []) + [progress]
            progress = self._prog[int(self.rng.integers(len(self._prog)))]
        c = self.cells_of(topic) | self.cells_of(start)
        self.worth[c] += 0.3 * (progress - float(self.worth[c].mean()))
        np.clip(self.worth, 0, 1, self.worth)

    def _ponder_from(self, rec, start, cur, depth):
        for _ in range(depth):
            r = self.foresee(cur)
            if r["msg"] is not None and r["sure"] < 0.6:      # 答えが割れたら、すぐ「知らない」とせず、もう少し考える
                r = self.foresee(cur, votes=2 * self.votes)
            if r["msg"] is None or r["sure"] < 0.5:
                rec["分からない"] = cur
                self._wonder(cur)
                break
            cur = r["msg"]
            rec["先"].append(cur)
        if len(rec["先"]) < 2:
            return rec
        new = rec["先"][1]                              # 直接は聞いていない「2つ先」
        old, _ = self.follow_hyp(start)
        if old is not None:
            if sorted(self.read(old)) == sorted(new):
                self.hyp[np.ix_(start, old)] = np.minimum(self.hyp[np.ix_(start, old)] * 1.05, 1)
                return rec
            rec["取り下げ"] = self.read(old)             # 考え直したら前の仮説と違った → 前の仮説を弱める
            self._forget(old)
            if self.revise_all:
                self._revise_similar(start, new)
        # 途中の出来事に似た、見聞きした記憶。start と mid と新しい考えが、この順に燃える
        mid = self.recall(self.cells_of(rec["先"][0]))
        toks = [x for p in new for x in p]
        pool = ~self.real
        if (~self.used[pool]).sum() < self.mem.k_event:
            return rec
        h = self._store(toks, pool)
        # 途中→新しい考え は、いま自分で予想できたばかりのつながりなので、known に入れて学ばない
        self._replay([start, mid, h] if mid is not None else [start, h], [] if mid is None else [mid])
        rec["仮説"] = new
        return rec

    def _revise_similar(self, start, new):
        """仮説が1つ外れたら、似た出来事を次々に思い出し、同じ外れ方をしている仮説も取り下げる。"""
        msg = self.read(start)
        cue = self.cells_of(msg)
        for _ in range(12):
            ev = self.recall(cue)
            if ev is None:
                break
            self._tire(ev, 2.0)
            old = self.read(ev)
            h, _ = self.follow_hyp(ev)
            if h is None or self._match(msg, old) < self.theta:
                continue
            of = {f: w for w, f in old}
            swap = {of[f]: w for w, f in msg if f in of and of[f] != w}
            if sorted((swap.get(w, w), f) for w, f in self.read(h)) != sorted(new):
                self._forget(h)

    def _forget(self, h):
        """取り下げた仮説の細胞を空ける。"""
        self.hyp[:, h] = 0
        self.e2e[h] = 0
        self.e2e[:, h] = 0
        self.mem.p2e.w[:, h] = 0
        self.mem.e2p.w[h] = 0
        self.used[h] = False
        self._tot = None
        self._msg.pop(h.tobytes(), None)

    def _match(self, msg, old):
        a, b = self.cells_of(msg), self.cells_of(old)
        g2 = self.gain ** 3
        return float(g2[a & b].sum() / (g2[a].sum() + 1e-9))

    def two_ahead(self, msg):
        """「その先の先は？」に、考えてできた近道（仮説の結合）だけで答える。途中の出来事は思い浮かべない。"""
        self.tired[:] = 0
        cue = self.cells_of(msg)
        got = {}
        for _ in range(self.votes * 4):
            if len(got) and sum(n for _, _, n in got.values()) >= self.votes:
                break
            ev = self.recall(cue)
            if ev is None:
                break
            old = self.read(ev)
            self._tire(ev, 1.0)
            m = self._match(msg, old)
            if m < self.theta:
                continue
            h, s = self.follow_hyp(ev)
            if h is None:
                continue
            of = {f: w for w, f in old}
            swap = {of[f]: w for w, f in msg if f in of and of[f] != w} if self.subst else {}
            out = tuple((swap.get(w, w), f) for w, f in self.read(h))
            k = tuple(sorted(out))
            g = got.setdefault(k, [out, 0.0, 0])
            g[1] += m * s
            g[2] += 1
        return max(got.values(), key=lambda x: x[1])[0] if got else None

    # ---- 知らないと気づいて聞く ----
    def _wonder(self, msg, a=1.0):
        self.wonder[self.cells_of(msg)] += a
        self.gaps = [m for m in self.gaps if sorted(m) != sorted(msg)][-30:] + [msg]

    def notice(self, before, now):
        """見聞きした「次」が思っていた先と違ったら驚く。驚いた出来事は気になり、聞きたくなる。"""
        self._used_links = []
        r = self.foresee(before)
        if r["msg"] is not None and sorted(r["msg"]) != sorted(now):
            self._wonder(before, 2.0)
            if self.prune:
                self._prune(r["msg"])
            return True
        return False

    def _prune(self, wrong):
        """外れた予想の刈り込み（Kim ほか 2014 を参考に自作）：いま半端に燃えて外れた「出来事→次」の結合だけを弱める。
        外れた先と同じ中身の仮説も、いま思い浮かんだので同じだけ弱まる。似た出来事を探しなおす手順は使わない。"""
        keep = 1 - self.prune
        links = list({(a.tobytes(), b.tobytes()): (a, b) for a, b in self._used_links}.values())
        cue = self.cells_of(wrong)
        self.tired[:] = 0
        hyps = {}
        for _ in range(12):
            h = self._recall_in(cue, ~self.real)
            if h is None or not self.used[h].all():
                break
            self._tire(h, 2.0)
            if self._match(wrong, self.read(h)) >= self.theta:
                hyps[h.tobytes()] = h
        hyps = list(hyps.values())
        if self.prune_random:                           # 対照：同じ数だけ、関係のない結合を弱める
            some = lambda pool: self._settle(self.rng.random(self.mem.ne), 0.3, pool)
            links = [(a, b) for a in (some(self.real) for _ in links) if (b := self.follow(a)) is not None]
            hyps = [some(~self.real) for _ in hyps]
        for a, b in links:
            self.nxt[np.ix_(a, b)] *= keep
        for h in hyps:
            self.hyp[:, h] *= keep
        self.pruned = getattr(self, "pruned", 0) + len(links) + len(hyps)

    def curious(self, threshold=2.0):
        """いちばん気になっている「知らないこと」。聞きたい気持ちがしきい値を超えていれば返す。"""
        self.wonder *= 0.99
        if not self.gaps:
            return None
        w = [self.want_to_ask(m) for m in self.gaps]
        k = int(np.argmax(w))
        return self.gaps[k] if w[k] >= threshold else None

    def asked(self, msg):
        self.wonder[self.cells_of(msg)] = 0
        self.gaps = [m for m in self.gaps if self.want_to_ask(m) > 0.5]

    def nothing_after(self, msg):
        """「そのあとは何もないよ」と教わる。"""
        self.ended[self.cells_of(msg)] = 1.0

    def want_to_ask(self, msg):
        c = self.cells_of(msg)
        g2 = self.gain[c] ** 3
        if (g2 * self.ended[c]).sum() / (g2.sum() + 1e-9) >= self.theta:
            return 0.0
        return float((g2 * self.wonder[c]).sum() / (g2.sum() + 1e-9))

    # ---- 言う ----
    def say(self, msg, ctx="話す"):
        """言いたいこと（語＋役）を文にする。最後の役（まし）は、その話し方でいつも最後に聞いた形（そう・たら）になる。"""
        base = max(self.last_role["話す"], key=self.last_role["話す"].get)
        d = self.last_role.get(ctx) or {base: 1}
        new = max(d, key=d.get)
        return self.gram.say([(w, new if f == base else f) for w, f in msg], ctx=ctx)
