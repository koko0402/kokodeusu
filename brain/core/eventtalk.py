"""箱庭で見聞きした出来事について話す：「誰が？」「なんで？」に文で答え、自分から一言足す。

    聞いた文 ─→ 出来事の記憶（events.py：誰が・誰に・何を を1回で覚える）
                   │  同じ場面で続いた出来事の細胞どうしを1回で結ぶ（わけ → 出来事 → そのあと）
                   ↓
    質問 ─→ 手がかりで出来事を呼び出す ─→（「なんで」なら1つ前の出来事へ）─→ 役ごとに語を読み出す
                                                                              ↓ 言いたいこと（語＋つなぎの語）
                                                    文法の細胞（grammar.py）が、聞かれた質問の種類に合った順番で言う
    答えたあと、その出来事の次につながる出来事を同じように読み出し、ふつうの話し方で一言足す。

人が決めているところ：質問の語（誰・何・なんで・どうして）を見つけること、手がかりから質問の語と文末（た の ？）を
取り除くこと。どの語をどの順で言うか、どの出来事を答えにするかは回路が決める。
"""
from __future__ import annotations

import numpy as np

from .events import EventMemory
from .grammar import GrammarSpeaker

ASK = {"誰": "誰", "何": "何", "なんで": "なんで", "どうして": "なんで", "どこ": "どこ"}
TELL = "話す"            # ふつうに話すとき（質問に答えるのではない）の場面


class EventTalker:
    def __init__(self, content, func, seed=0, chain=True, ctx=True, fade=0.3, lemma=None, **kw):
        self.func = list(func)
        self.fset = set(func)
        self.mem = EventMemory(content, func, seed=seed, **kw)
        self.gram = GrammarSpeaker(func, seed=seed)
        self.chain_on, self.ctx_on, self.fade = chain, ctx, fade
        self.lemma = dict(lemma or {})
        self.nxt = np.zeros((self.mem.ne, self.mem.ne), np.float32)   # 出来事の細胞 → 次の出来事の細胞
        self.prev_ev = None
        self.after: dict[str, dict[str, int]] = {}
        self.role_func = set()

    # ---- 聞く ----
    def hear(self, toks, new_scene=False):
        """見聞きした出来事の文。同じ場面の中で続いた出来事は、出来事の細胞どうしを1回で結ぶ。"""
        if new_scene:
            self.prev_ev = None
        self.mem.listen(toks)
        ev = self.mem.last
        if self.chain_on and self.prev_ev is not None:
            self.nxt[np.ix_(self.prev_ev, ev)] = 1.0
        self.prev_ev = ev
        self.gram.learn(toks, TELL if self.ctx_on else None)
        for a, b in zip(toks, toks[1:]):
            if a not in self.fset and b in self.fset:
                self.role_func.add(b)
                d = self.after.setdefault(a, {})
                d[b] = d.get(b, 0) + 1

    def sleep(self):
        """夜。出来事の記憶（速く覚える側）は薄れ、文法の細胞（ゆっくり覚える側）はそのまま残る。"""
        if self.fade < 1:
            self.mem.fade(self.fade)
            self.nxt *= self.fade
        self.prev_ev = None

    def overhear(self, question, answer):
        """まわりの人のやりとり（質問と答え）を聞く。答えの話し方だけを、質問の種類ごとに覚える。"""
        kind = self._kind(question)
        self.gram.learn(answer, (kind or TELL) if self.ctx_on else None)

    # ---- 答える ----
    def _kind(self, q):
        for w in q:
            if w in ASK:
                return ASK[w]
        return None

    def _cue(self, q):
        out, skip = [], False
        for t, w in enumerate(q):
            if w in ASK:
                skip = True                           # 質問の語と、その直後のつなぎの語は手がかりにしない
                continue
            if skip and w in self.fset:
                skip = False
                continue
            skip = False
            if w in ("の", "？", "?"):
                continue
            out.append(self.lemma.get(w, w))     # 「行っ（た）」→「行き（ました）」。会話版では fugashi の基本形がこの役をする
        # 聞かれた言い方（渡し た）を、覚えたときの言い方（渡し まし）にそろえる
        for t in range(len(out) - 1):
            d = self.after.get(out[t])
            if d and out[t + 1] in self.fset and out[t + 1] not in d:
                out[t + 1] = max(d, key=d.get)
        return [w for w in out if w in self.mem.content or w in self.mem.func]

    def _event(self, ed):
        return np.nonzero(ed > 0)[0]

    def _step(self, ev, back=False):
        """出来事の細胞の組から、つながった出来事の細胞の組へ（back=True なら1つ前へ）。"""
        x = np.zeros(self.mem.ne, np.float32)
        x[ev] = 1.0
        d = (self.nxt @ x) if back else (x @ self.nxt)
        if d.max() <= 0:
            return None
        k = self.mem.k_event
        top = np.partition(d, -k)[-k]
        return np.nonzero(d >= max(top, 1e-6))[0]

    def read(self, ev, rel=0.3, absmin=6):
        """出来事の細胞の組 ev から、役ごとに語を読み出す（言いたいこと）。"""
        ed = np.zeros(self.mem.ne)
        ed[ev] = 24.0
        none = np.zeros(self.mem.np_, bool)
        said = {}
        for f in sorted(self.role_func):
            s = self.mem.readout(ed, none, f)
            if s.max() > 0:
                said[f] = (self.mem.names[int(np.argmax(s))], float(s.max()))
        if not said:
            return []
        top = max(v for _, v in said.values())
        best = {}
        for f, (w, v) in said.items():
            if v >= max(absmin, rel * top) and (w not in best or v > best[w][1]):
                best[w] = (f, v)
        return [(w, f) for w, (f, v) in best.items()]

    def answer(self, q):
        """質問に文で答え、自分から一言足す。(答えの語の列, 一言の語の列)"""
        kind = self._kind(q)
        ed, _ = self.mem.recall(self._cue(q))
        ev = self._event(ed)
        if not len(ev):
            return [], []
        target = ev
        if kind == "なんで":
            target = self._step(ev, back=True) if self.chain_on else None
            if target is None:
                return [], []
        ans = self.gram.say(self.read(target), ctx=kind if self.ctx_on else None)
        more = []
        nxt = self._step(ev) if self.chain_on else None
        if nxt is not None and kind != "なんで":
            more = self.gram.say(self.read(nxt), ctx=TELL if self.ctx_on else None)
        return ans, more
