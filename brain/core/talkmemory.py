"""会話の出来事の記憶：相手が話した「〇〇に〇〇を〜した」を1回聞いて覚え、あとで聞かれたら答える。

中身は brain/core/events.py の出来事の記憶（1ミリ秒刻みの LIF＋STDP）。
会話に新しい語が出るたびに、その会話で聞いた語だけで記憶を作り直し、聞いた文を順に聞き直す
（覚える語を会話の中の語に絞ると、細胞の数が数百個で済む）。

聞かれたかどうかの見分けだけは人が決めている：「何・誰・どこ」の直後につなぎの語があれば、
そのつなぎの語の役を聞かれたとみなす（例：「何を買ったんだっけ？」→「を」の役を思い出す）。
"""
from __future__ import annotations

import numpy as np

from .events import EventMemory
from .replay import SeqReplay

ASK_WORDS = ("何", "誰", "どこ", "なに", "だれ")
ENDS = ("。", "！", "？", "!", "?")


class TalkMemory:
    def __init__(self, func_words, seed=0, max_sent=60, **kw):
        """kw は EventMemory にそのまま渡す（binding=False で言葉の集まりとして覚える比べ役）。"""
        self.kw = kw
        self.func_all = set(func_words)
        self.seed, self.max_sent = seed, max_sent
        self.sents: list[list[str]] = []
        self.mem = None
        self.vocab: set[str] = set()
        self.after: dict[str, dict[str, int]] = {}   # 中身の語のあとに、どのつなぎの語を聞いたか
        self.surf: list[list[str]] = []                # 聞いた文の、聞いたままの形（言い直しに使う）
        self.replay = None
        self.last_surface = None
        self.said = None                               # 最後に文で答えた内容

    def _count(self, s):
        for a, b in zip(s, s[1:]):
            if a not in self.func_all and b in self.func_all:
                d = self.after.setdefault(a, {})
                d[b] = d.get(b, 0) + 1

    def _usual(self, cue):
        """手がかりの「中身の語＋つなぎの語」を、その語のあとによく聞いたつなぎの語に置き換える
        （「遊ん だ」と聞かれても、覚えたときの「遊び まし」に合わせて思い出す）。"""
        out = list(cue)
        for t in range(len(out) - 1):
            d = self.after.get(out[t])
            if d and out[t + 1] in self.func_all and out[t + 1] not in d:
                out[t + 1] = max(d, key=d.get)
        return out

    def tokens(self, text, tagger):
        """単語に分け、中身の語は基本形にそろえる（「買っ」「買い」→「買う」）。分け方と基本形は fugashi に頼る。"""
        out, surf = [], []
        for w in tagger(text):
            surf.append(w.surface)
            lemma = getattr(w.feature, "lemma", None)
            keep = w.surface in self.func_all or w.surface in ASK_WORDS or not lemma or "-" in str(lemma)
            out.append(w.surface if keep else str(lemma))
        self.last_surface = (tuple(out), surf)
        return out

    @staticmethod
    def split(toks):
        out, cur = [], []
        for w in toks:
            cur.append(w)
            if w in ENDS:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
        return [s for s in out if len(s) >= 3]

    def _build(self):
        func = sorted({w for s in self.sents for w in s if w in self.func_all} | {"が", "を", "に"})
        content = sorted({w for s in self.sents for w in s if w not in self.func_all})
        self.mem = EventMemory(content, func, seed=self.seed, **self.kw)
        self.replay = SeqReplay(sorted({w for s in self.surf for w in s}), self.mem.ne, seed=self.seed)
        for s, sf in zip(self.sents, self.surf):
            self.mem.listen(s)
            self.replay.learn(sf, self.mem.last)
        self.vocab = set(content) | set(func)

    def question(self, toks):
        """聞かれている役（つなぎの語）と手がかりの語。聞かれていなければ None。"""
        for t in range(len(toks) - 1):
            if toks[t] in ASK_WORDS and toks[t + 1] in self.func_all:
                cue = [w for q, w in enumerate(toks) if q not in (t, t + 1) and w not in ENDS]
                return toks[t + 1], cue
        return None

    def hear(self, toks):
        """相手の発言を聞く。質問なら覚えたことから答えを返す（答えられなければ None）。
        答えの語を返し、思い出した出来事を語順の記憶から言い直した文を self.said に入れる。"""
        self.said = None
        q = self.question(toks)
        if q is not None:
            if self.mem is None:
                return None
            p, cue = q
            if p not in self.mem.func:
                return None
            cue = [w for w in self._usual(cue) if w in self.vocab]
            got, score = self.mem.ask(cue, p)
            if got is None or score.max() < 2:
                return None
            # 答えの語も手がかりに足して出来事を呼び出し、その出来事を順に言い直す
            ed, _ = self.mem.recall([got, p] + cue)
            said = self.replay.say(np.nonzero(ed > 0)[0])
            if said and any(self.mem_lemma(w) == got for w in said):
                self.said = "".join(said)
            return got
        surf = self.last_surface[1] if self.last_surface and list(self.last_surface[0]) == list(toks) else list(toks)
        new = self.split(toks)
        if not new:
            return None
        news = self.split(surf) if len(surf) == len(toks) else new
        if len(news) != len(new):
            news = new
        self.sents = (self.sents + new)[-self.max_sent:]
        self.surf = (self.surf + news)[-self.max_sent:]
        for x in new:
            self._count(x)
        if self.mem is None or any(w not in self.vocab for s in new for w in s) or \
                any(w not in self.replay.idx for s in news for w in s):
            self._build()
        else:
            for s, sf in zip(new, news):
                self.mem.listen(s)
                self.replay.learn(sf, self.mem.last)
        return None

    def mem_lemma(self, surface):
        """言い直した文の語（聞いたままの形）を、記憶の語（基本形）に戻す。"""
        for s, sf in zip(self.sents, self.surf):
            for a, b in zip(s, sf):
                if b == surface:
                    return a
        return surface
