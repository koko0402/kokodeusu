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

    @classmethod
    def load(cls, base_path, flow_path, mood: Mood):
        base = MimicBrain.load(base_path)
        z = np.load(flow_path)
        cells = FlowCells(base.voc.n)
        cells.load_state(z)
        field = FlowField(cells.n, seed=int(z["seed"]))
        field.load_state(z)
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

    def reply(self, heard, mine=None, before=None, rng=None, n_rec=12, n_gen=6, w_mood=0.1, w_ease=0.02,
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
        if only != "思い出し":
            for k, s in list(cands[:n_gen]):
                g = bag(self.b.voc.content(s), self.b.voc.n)
                new = self.b.speak.say(*g, heard, rng, gain=self.mood.cell_gain())
                if new:
                    cands.append(("組み立て", np.array(new, np.int64)))
        if only and any(r == only for r, _ in cands):
            cands = [c for c in cands if c[0] == only]
        sc = self.match(h, [s for _, s in cands])
        none = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        sc = sc + np.array([w_mood * self.mood.pull(s) for _, s in cands])
        sc = sc + w_ease * np.array([self.b.speak.logprob(s[:40], *none, heard) for _, s in cands])
        k = int(np.argmax(sc))
        if info is not None:
            info["候補"] = sorted(((float(v), r, self.b.text(s)) for v, (r, s) in zip(sc, cands)), reverse=True)
        return list(cands[k][1]), cands[k][0], float(sc[k])
