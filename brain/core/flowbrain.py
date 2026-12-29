"""第4版の脳：第3版の脳（話す野・記憶）に、話の流れの回路（flow.py）と機嫌（mood.py）を
つないだもの。出来事の記憶（events.py）は単体で確かめた段階で、会話にはまだつないでいない。

返事の決め方
    1. 相手の話を、語・語順・結びつきの細胞で順に聞き、意味の場に形を作る
    2. 場の形が近い発言を、記憶から思い出す（第3版は「言葉の集まり」の近さで思い出していた）
    3. 話す野が、思い出した中身と機嫌から新しい文も組み立てる
    4. 候補を自分で読み直し、流れへの合い方・機嫌との合い方で1つ選ぶ
"""
from __future__ import annotations

import numpy as np

from .flow import FlowCells, FlowField
from .mimic import MimicBrain, bag
from .mood import Mood


class FlowBrain:
    def __init__(self, base: MimicBrain, cells: FlowCells, field: FlowField, mood: Mood):
        self.b, self.cells, self.field, self.mood = base, cells, field, mood
        self.said: np.ndarray | None = None       # 記憶にある発言の番号
        self.shape = None                         # その発言の、場の形
        self.feel = None                          # その発言の快・不快
        self.w_ear = 0.05                         # 耳が「自然」と感じる分の後押し
        self.satiate = True                       # 言いたいことが言えたら後押しをやめる
        self.beta = 5.0                           # 組み立てるとき、意味の場が上から後押しする強さ
        self.rel, self.w_rel = None, 0.0          # 文と文のつながりの細胞（relation.py）とその効き

    @classmethod
    def load(cls, base_path, flow_path, mood: Mood):
        base = MimicBrain.load(base_path)
        z = np.load(flow_path)
        cells = FlowCells(base.voc.n)
        cells.load_state(z)
        field = FlowField(cells.n, d=int(z["E"].shape[2]), seed=int(z["seed"]))
        field.load_state(z)
        root = __import__("pathlib").Path(flow_path).parent
        if (root / "v4_speak.npz").exists():       # 教材全部で学び直した話す野
            s = np.load(root / "v4_speak.npz")
            base.speak.read.W[:] = s["W"]
            base.speak.read.b[:] = s["b"]
        if (root / "v3_ear.npz").exists():         # 言う前に自分の文を聞いて確かめる耳
            base.load_ear(root / "v3_ear.npz")
        return cls(base, cells, field, mood)

    def remember(self, utts, ids, min_len=4, fired=None) -> None:
        """思い出せる発言（読んだ会話の返事）を、場の形にして記憶に並べる。"""
        ids = np.array([i for i in ids if len(utts[i]) >= min_len and 1 not in utts[i]])
        ptr = fired if fired is not None else self.cells.hear(utts)
        T = self.field.T
        self.shape = T.cat([self.field.reply(ptr, ids[s:s + 4096])[0] for s in range(0, len(ids), 4096)])
        self.said = ids
        self.utts = utts
        self.feel = np.array([self.mood.feel(utts[i]) for i in ids], np.float32)

    def think(self, heard, mine=None, before=None):
        """相手の話（と直前の流れ）を聞いたときの、意味の場の形。"""
        us = [np.asarray(u, np.int64) if u is not None else np.zeros(0, np.int64) for u in (heard, mine, before)]
        return self.field.context(self.cells.hear(us), np.array([[0, 1, 2]]))[0][0]

    def match(self, h, sents) -> np.ndarray:
        y = self.field.reply(self.cells.hear([np.asarray(s, np.int64) for s in sents]), np.arange(len(sents)))[0]
        return (y @ h).numpy()

    def compose(self, h, gist, heard, rng, beta=8.0, temp=0.7, top=40, max_len=30, goal=None) -> list[int]:
        """意味の場の形 h を手がかりに、1語ずつ文を組み立てる。

        話す野が次の語の候補を出すと、意味の場がそれぞれの語（と、直前の語との語順の細胞）を
        どれだけ「言いたいことに合う」と感じるかで、上から後押しする（予想による下ごしらえ）。
        goal: 言いたいことが言えた、と感じる合い方。ここまで来ると後押しが弱まり、言い終えやすくなる。
        """
        sp, V = self.b.speak, self.b.voc.n
        Er = self.field.E[3]
        if not hasattr(self, "_hw") or self._hw[0] is not h:
            self._hw = (h, (Er @ h).numpy())          # 場の形と、各細胞の合い方
        fit = self._hw[1]
        gi = np.asarray(gist[0], np.int64)
        gw = np.asarray(gist[1], np.float32).copy()
        gain = self.mood.cell_gain()
        tired = np.ones(V, np.float32)
        out = [2, 2]
        for _ in range(max_len):
            p = sp.read.out1(*sp.hs(out, gi, gw, heard))
            p[:3] = 0
            p *= tired
            if gain is not None:
                p *= gain
            cand = np.argpartition(-p, top)[:top]
            bonus = fit[cand].copy()
            if self.cells.use_order and out[-1] > 3:
                cell = self.cells.order.run(np.full(len(cand), out[-1]), cand)
                ok = cell >= 0
                bonus[ok] += fit[V + cell[ok]]
            bonus[cand == 3] = 0.0                     # 言い終える判断は話す野にまかせる
            push = beta
            if goal is not None and len(out) > 2:      # 言えた分だけ後押しが弱まる（満足）
                done = float(self.match(h, [out[2:]])[0])
                push = beta * max(0.0, 1.0 - done / goal)
            q = np.log(p[cand] + 1e-12) / temp + push * bonus
            q = np.exp(q - q.max())
            w = int(cand[rng.choice(len(cand), p=q / q.sum())])
            if w == 3:
                break
            out.append(w)
            tired[w] *= 0.05 if w >= self.b.voc.n_func else 0.6
            gw[gi == w] = 0.0
        return out[2:]

    def reply(self, heard, mine=None, before=None, rng=None, n_rec=12, n_gen=6, n_try=2, w_mood=0.1, w_ease=0.02,
              only=None, info=None):
        """返事を1つ選ぶ。w_mood: 機嫌の効き（場の近さ −1〜1 と同じものさし。0.1 までなら
        調整用の会話で10択の成績が落ちない）。only: 「思い出し」「組み立て」の一方だけを使う。"""
        rng = rng or np.random.default_rng()
        h = self.think(heard, mine, before)
        near = (self.shape @ h).numpy() + w_mood * self.mood.gain * self.mood.m * self.feel
        top = np.argpartition(-near, n_rec)[:n_rec]
        top = top[np.argsort(-near[top])]
        cands = [("思い出し", self.utts[self.said[i]]) for i in top
                 if self.utts[self.said[i]].tolist() != np.asarray(heard).tolist()]
        goal = float(near[top[0]]) if self.satiate else None
        if only != "思い出し":
            for k, s in [c for c in cands[:n_gen] for _ in range(n_try)]:
                g = bag(self.b.voc.content(s), self.b.voc.n)
                new = (self.compose(h, g, heard, rng, beta=self.beta, goal=goal) if self.beta > 0 else
                       self.b.speak.say(*g, heard, rng, gain=self.mood.cell_gain()))
                if new:
                    cands.append(("組み立て", np.array(new, np.int64)))
        if only and any(r == only for r, _ in cands):
            cands = [c for c in cands if c[0] == only]
        ear = self.b.ear
        if ear is not None:     # 言う前に自分の文を聞いて、不自然な組み立ては捨てる
            judged = [(r, x, ear.judge(x) - self.b.floor_for(x)) for r, x in cands]
            cands = [(r, x) for r, x, j in judged if r == "思い出し" or j >= 0]
            nat = np.array([j for r, x, j in judged if r == "思い出し" or j >= 0])
        sc = self.match(h, [s for _, s in cands])
        if ear is not None:
            sc = sc + self.w_ear * np.minimum(nat, 1.0)
        none = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        sc = sc + np.array([w_mood * self.mood.pull(s) for _, s in cands])
        sc = sc + w_ease * np.array([self.b.speak.logprob(s[:40], *none, heard) for _, s in cands])
        if self.rel is not None and self.w_rel > 0 and len(cands) > 1:
            # 相手の文の終わり方に、返事の始まり方が続きやすいか。候補どうしのばらつきを意味の場の点にそろえて足す
            g = self.rel.score(heard, [s for _, s in cands])
            f = self.match(h, [s for _, s in cands])
            sc = sc + self.w_rel * f.std() * (g - g.mean()) / (g.std() + 1e-6)
        k = int(np.argmax(sc))
        if info is not None:
            info["候補"] = sorted(((float(v), r, self.b.text(s)) for v, (r, s) in zip(sc, cands)), reverse=True)
        return list(cands[k][1]), cands[k][0], float(sc[k])
