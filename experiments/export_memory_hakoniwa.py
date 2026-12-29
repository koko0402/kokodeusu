"""箱庭の「出来事を覚える」場面の記録を作る → hakoniwa/memory-data.js

    python experiments/export_memory_hakoniwa.py

シェエの脳（brain/core/talkmemory.py → events.py、1ミリ秒刻みの LIF＋STDP）に、
ノヴァ・ニア・ネオが物を渡し合う3つの出来事を1回ずつ聞かせ、そのあと6つの質問をする。
そのときの結びつきの細胞・出来事の細胞・語の細胞の発火を10ミリ秒ごとに記録する。
比べ役として、同じ文を「言葉の集まり」として覚える脳（binding=False）の答えも記録する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BIN = 10   # ms

EVENTS = [("ノヴァ", "ネオ", "本", "book"), ("ネオ", "ニア", "パン", "bread"), ("ニア", "ノヴァ", "コップ", "cup")]
WHO = {"ノヴァ": 0, "ニア": 1, "シェエ": 2, "ネオ": 3}
QUESTIONS = [("ニア", "誰がネオに渡したの？", "ノヴァ"), ("ネオ", "ノヴァが誰に渡したの？", "ネオ"),
             ("ノヴァ", "ネオが何を渡したの？", "パン"), ("ネオ", "誰がノヴァに渡したの？", "ニア"),
             ("ノヴァ", "ニアが誰に渡したの？", "ノヴァ"), ("ニア", "誰がニアに渡したの？", "ネオ")]


class Rec:
    """LIF 集団の step を包んで、発火した細胞を時間の区切りごとにためる。"""
    def __init__(self, mem):
        self.mem, self.t, self.bins, self.marks = mem, 0, [], []
        self.on = False
        pops = {"pair": mem.pair, "event": mem.event, "word": mem.word}
        self.cur = {k: set() for k in pops}
        for name, pop in pops.items():
            orig = pop.step

            def step(*a, _o=orig, _n=name, **k):
                s = _o(*a, **k)
                if self.on:
                    self.cur[_n].update(np.nonzero(s)[0].tolist())
                    if _n == "pair":          # pair は毎ミリ秒必ず進むので、時間の基準にする
                        self.t += 1
                        if self.t % BIN == 0:
                            self.flush()
                return s
            pop.step = step

    def flush(self):
        w = {}
        for c in self.cur["word"]:
            w[c // 8] = w.get(c // 8, 0) + 1
        self.bins.append([sorted(self.cur["pair"]), sorted(self.cur["event"]), [[k, v] for k, v in sorted(w.items())]])
        for k in self.cur:
            self.cur[k] = set()

    def take(self):
        if any(self.cur.values()):
            self.flush()
        b, m = self.bins, self.marks
        self.bins, self.marks, self.t = [], [], 0
        return b, m


def tg_surface(text, tg):
    return [w.surface for w in tg(text)]


def main():
    import fugashi
    from brain.core.talkmemory import TalkMemory
    from experiments.v3_stage1 import load_corpus
    words = load_corpus()[0]
    tg = fugashi.Tagger()
    texts = [f"{a}が{b}に{x}を渡しました。" for a, b, x, _ in EVENTS]
    # 会話に出る語を先に全部聞かせて記憶を作っておく（新しい語で作り直すと記録が切れるため、本番の前に同じ文で語だけそろえる）
    tm = TalkMemory(words[:120], seed=3)
    bag = TalkMemory(words[:120], seed=3, binding=False)
    toks = [tm.tokens(t, tg) for t in texts]
    tm.sents = [s for t in toks for s in tm.split(t)]
    tm._build()          # 語をそろえるためだけに作り、すぐ空の記憶に置き換える
    from brain.core.events import EventMemory
    func = sorted({w for s in tm.sents for w in s if w in tm.func_all} | {"が", "を", "に"})
    content = sorted({w for s in tm.sents for w in s if w not in tm.func_all})
    tm.mem = EventMemory(content, func, seed=3)
    tm.sents, tm.after = [], {}
    from brain.core.replay import SeqReplay
    surf_all = [tg_surface(t, tg) for t in texts]
    rp = SeqReplay(sorted({w for s in surf_all for w in s}), tm.mem.ne, seed=3)
    rec = Rec(tm.mem)
    steps = []
    for (a, b, x, item), t, s in zip(EVENTS, texts, toks):
        pairs = tm.mem._pairs(s)
        rec.on = True
        tm.sents.append(s)
        tm._count(s)
        tm.mem.listen(s)
        rec.on = False
        rp.learn(tg_surface(t, tg), tm.mem.last)
        bins, _ = rec.take()
        marks = [[i * 60 // BIN, (c or "") + "＋" + (f or "")] for i, (c, f) in enumerate(pairs)]
        marks.append([len(pairs) * 60 // BIN, "出来事として結ぶ"])
        bag.hear(s)
        steps.append({"kind": "listen", "text": t, "giver": WHO[a], "receiver": WHO[b], "item": item, "bins": bins, "marks": marks})
    for asker, q, ans in QUESTIONS:
        qt = tm.tokens(q, tg)
        p, cue = tm.question(qt)
        cue2 = [w for w in tm._usual(cue) if w in tm.vocab]
        pairs = tm.mem._pairs(cue2)
        rec.on = True
        got, _ = tm.mem.ask(cue2, p)
        n_ask = rec.t // BIN
        ed, _ = tm.mem.recall([got, p] + cue2)     # 答えの語も手がかりに足して、出来事を呼び出し直す
        rec.on = False
        bins, _ = rec.take()
        n_read = len(pairs) * 60 // BIN
        marks = [[i * 60 // BIN, (c or "") + "＋" + (f or "")] for i, (c, f) in enumerate(pairs)]
        marks += [[n_read, "手がかりから出来事を呼び出す"], [n_read + 8, f"「{p}」の役の語を思い出す"],
                  [n_ask, f"「{got}＋{p}」も足して、出来事を呼び出し直す"]]
        trace = []
        said = rp.say(np.nonzero(ed > 0)[0], rec=trace)
        seqs = [sorted(np.nonzero(n >= 2)[0].tolist()) for n, _ in trace]
        steps.append({"kind": "ask", "text": q, "asker": WHO[asker], "open": p, "answer": got, "truth": ans,
                      "bag": bag.hear(qt), "bins": bins, "marks": marks, "said": said, "seq": seqs})
        print("　言い直し:", "".join(said), flush=True)
        print(q, "→", got, "（言葉の集まり:", steps[-1]["bag"], "）", flush=True)
    out = {"n_seq": rp.n_seq, "bin": BIN, "n_pair": tm.mem.np_, "n_event": tm.mem.ne, "words": tm.mem.names, "steps": steps}
    (ROOT / "hakoniwa" / "memory-data.js").write_text(
        "window.HAKONIWA_MEMORY=" + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("書き出し:", sum(len(s["bins"]) for s in steps), "区切り")


if __name__ == "__main__":
    main()
