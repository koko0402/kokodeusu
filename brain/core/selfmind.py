"""第3版・2段目：1段目で会話を覚えた脳に、自分で考えて動く仕組みを足す。

足すのは次のものだけで、何を言うか・いつ聞くかの決まりは書かない。

    欲求       さみしさ（相手の反応がないとたまる）と、知りたさ（相手の言葉が予想と
               外れた大きさ。驚き）。
    学び直し   相手が実際に言ったことと自分の予想のずれで、予想野の重みを直す。
               正解を教える先生はいない。相手の言葉そのものが手がかり。
    好み       返事の候補を選ぶとき、そのときの気持ち（さみしい／知りたい）ごとに
               「どの言葉を含む返事を選ぶか」の好みを持つ。言ったあとに欲求が
               満たされたら、その好みを強める（ドーパミンのような報酬, 強化学習）。
    夜         その日の会話を順番を崩して思い返し、予想野をもう一度直す。

教えていないのに出てきたら「自分で身につけた」と言える振る舞い：
    驚いたあとに聞き返す／相手の好きな話を自分から振る／黙ると自分から話しかける。
"""
from __future__ import annotations

import numpy as np

from .mimic import MimicBrain, gist_from

N_STATE = 4          # 気持ちの組み合わせ: (知りたい 低/高) × (さみしい 低/高)


class SelfMind:
    def __init__(self, brain: MimicBrain, rng: np.random.Generator, drives=True, relearn=True,
                 night=True, lr_online=0.6, lr_pref=0.3, temp=0.5):
        self.b = brain
        self.rng = rng
        self.drives, self.relearn, self.night_on = drives, relearn, night
        self.lr_online, self.lr_pref, self.temp = lr_online, lr_pref, temp
        V = brain.voc.n
        self.pref = np.zeros((N_STATE, V), np.float32)     # 気持ちごとの言葉の好み
        self.lonely = 0.3
        self.curious = 0.0
        self.surprise_avg = None
        self.day_log: list[tuple] = []                     # 夜に思い返す場面
        self.last = None                                   # 直前の自分の選択（報酬待ち）

    # ---- 気持ち ---------------------------------------------------------
    def state(self) -> int:
        s_cur = int(self.curious > 0.5)
        s_lon = int(self.lonely > 0.5)
        return s_cur * 2 + s_lon

    def surprise(self, heard, context) -> float:
        """相手の言葉が予想からどれだけ外れたか（中身の語の平均の情報量, 慣れで割った分）。"""
        c = self.b.voc.content(heard)
        if len(c) == 0 or context is None:
            return 0.0
        p = self.b.expect(*context)
        prior = self.b.prior
        return float(np.mean(np.log((prior[c] + 1e-5) / (p[c] + 1e-5)).clip(0, None)))

    # ---- 聞く -----------------------------------------------------------
    def hear(self, heard, context, engaged: float) -> dict:
        """相手の発言を聞く。context は自分が言う前の (聞いた, 自分, その前) = 予想の手がかり。

        engaged: 相手がこちらの話に乗ってきた度合い（こちらの中身の語を使った割合など）。
        """
        info = {"驚き": self.surprise(heard, context), "学べた量": 0.0, "報酬": 0.0}
        # 学び直し：予想と実際のずれで予想野を直す
        if self.relearn and context is not None:
            info["学べた量"] = self._learn(context, heard, self.lr_online)
            self.day_log.append((context, heard))
        # 欲求の変化
        s = info["驚き"]
        self.surprise_avg = s if self.surprise_avg is None else 0.9 * self.surprise_avg + 0.1 * s
        drop_lonely = 0.5 * engaged * self.lonely
        self.lonely = float(np.clip(self.lonely - drop_lonely, 0, 1))
        cur_before = self.curious
        self.curious = float(np.clip(0.6 * self.curious + 0.4 * s / (self.surprise_avg + 1e-6) * 0.5, 0, 1))
        # 報酬：さみしさが減った分＋学べた分（知りたさが強いほど重い）
        if self.drives and self.last is not None:
            r = drop_lonely + cur_before * info["学べた量"]
            info["報酬"] = r
            self._reinforce(r)
        self.last = None
        return info

    def _learn(self, context, heard, lr) -> float:
        b = self.b
        c = b.voc.content(heard)
        if len(c) == 0:
            return 0.0
        a, r = b.pred.code(*context)
        tg = np.zeros((1, b.voc.n), np.float32)
        tg[0, c] = 1.0 / len(c)
        before = float(-np.log(b.pred.read.out1(a, r)[c] + 1e-9).mean())
        b.pred.read.learn([(a, r)], tg, lr)
        after = float(-np.log(b.pred.read.out1(a, r)[c] + 1e-9).mean())
        b.mem.store(a, self._remember(heard))
        return max(0.0, before - after)

    def _remember(self, heard) -> int:
        self.b.utts.append(np.asarray(heard, np.int64))
        return len(self.b.utts) - 1

    # ---- 話す -----------------------------------------------------------
    def speak(self, heard, mine=None, before=None) -> tuple[list[int], dict]:
        b = self.b
        p, gist, cands = b.candidates(heard, mine, before, self.rng, n_gen=4, n_rec=6)
        if not cands:
            return [], {}
        st = self.state()
        base = np.array([b.score(p, gist, heard, s) for _, s in cands])
        feats = [np.unique(np.asarray(s)) for _, s in cands]
        learned = np.array([self.pref[st, f].sum() / np.sqrt(len(f) + 1) for f in feats])
        z = (base + learned) / self.temp
        pi = np.exp(z - z.max())
        pi /= pi.sum()
        k = int(self.rng.choice(len(cands), p=pi))
        self.last = (st, feats, pi, k)
        return list(cands[k][1]), {"出どころ": cands[k][0], "気持ち": st}

    def _reinforce(self, r: float) -> None:
        st, feats, pi, k = self.last
        base = getattr(self, "_rbase", 0.0)
        adv = r - base
        self._rbase = 0.95 * base + 0.05 * r
        for i, f in enumerate(feats):
            g = (1.0 if i == k else 0.0) - pi[i]
            if abs(g) > 1e-4:
                self.pref[st, f] += self.lr_pref * adv * g / np.sqrt(len(f) + 1)

    def tick_silence(self, dt: float = 1.0) -> bool:
        """相手が黙っている時間。さみしさがたまり、強くなると自分から話しかける。"""
        self.lonely = float(np.clip(self.lonely + 0.15 * dt, 0, 1))
        return self.drives and self.lonely > 0.7

    def open_talk(self, memory_hint=None) -> list[int]:
        """自分から話しかける。何を言うかは、最近の会話で驚いた（気になった）ことを手がかりに、
        予想と記憶から選ぶ。話題の決まりはない。"""
        hint = memory_hint if memory_hint is not None else np.zeros(0, np.int64)
        out, _ = self.speak(hint)
        return out

    # ---- 夜 -------------------------------------------------------------
    def night(self, passes: int = 2) -> None:
        if not self.night_on or not self.day_log:
            self.day_log = []
            return
        for _ in range(passes):
            for i in self.rng.permutation(len(self.day_log)):
                ctx, heard = self.day_log[i]
                self._learn_quiet(ctx, heard, self.lr_online * 0.5)
        self.day_log = []

    def _learn_quiet(self, context, heard, lr):
        b = self.b
        c = b.voc.content(heard)
        if len(c) == 0:
            return
        a, r = b.pred.code(*context)
        tg = np.zeros((1, b.voc.n), np.float32)
        tg[0, c] = 1.0 / len(c)
        b.pred.read.learn([(a, r)], tg, lr)


def gist_of(brain: MimicBrain, words: list[str]):
    ids = np.array([brain.voc.index[w] for w in words if w in brain.voc.index], np.int64)
    return ids, np.full(len(ids), 1.0 / np.sqrt(max(1, len(ids))), np.float32)


__all__ = ["SelfMind", "gist_of", "gist_from"]
