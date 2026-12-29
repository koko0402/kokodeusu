"""同じ語が別の役で何度も出る会話で、「誰が誰に何を」を答えられるか → results/v9_ring.json

    python experiments/v9_ring.py

「母が妹に花を渡しました」「妹が父に手紙を渡しました」「父が母に本を渡しました」のように、
人が「渡した側」にも「もらった側」にもなる3文を聞かせてから、9つの質問をする。
質問は手がかりの人を1人だけ入れる（「誰が母に渡したの？」→父、「母が誰に渡したの？」→妹）。
「母」は2つの文に出てくるので、語の集まりとしてしか覚えない脳は、どちらの文かを区別できない。
会話の脳と同じ入口（brain/core/talkmemory.py）を使い、質問も話し言葉で聞く。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PEOPLE = "母 父 妹 兄 姉 弟 先生 友達 祖母".split()
THINGS = "花 手紙 本 写真 お菓子 傘 地図 時計 鍵".split()
VERBS = [("渡しました", "渡したの"), ("貸しました", "貸したの"), ("送りました", "送ったの")]


def trial(seed, kw):
    import fugashi
    from brain.core.talkmemory import TalkMemory
    from experiments.v3_stage1 import load_corpus
    words = load_corpus()[0]
    rng = np.random.default_rng(seed)
    tg = fugashi.Tagger()
    tm = TalkMemory(words[:120], seed=seed, **kw)
    a, b, c = rng.choice(PEOPLE, 3, replace=False)
    x, y, z = rng.choice(THINGS, 3, replace=False)
    v, vq = VERBS[seed % len(VERBS)]
    ev = [(a, b, x), (b, c, y), (c, a, z)]
    for s, r, t in ev:
        tm.hear(tm.tokens(f"{s}が{r}に{t}を{v}。", tg))
    res = []
    for s, r, t in ev:
        for q, ans in ((f"誰が{r}に{vq}？", s), (f"{s}が誰に{vq}？", r), (f"{s}が何を{vq}？", t)):
            got = tm.hear(tm.tokens(q, tg))
            res.append({"q": q, "ans": str(ans), "got": got})
    return res


def main():
    out = {}
    for name, kw in (("結びつきあり", {}), ("言葉の集まり", {"binding": False})):
        rs = [r for s in range(10) for r in trial(s, kw)]
        out[name] = {"問題": len(rs), "正解": float(np.mean([r["got"] == r["ans"] for r in rs])),
                     "答えなかった": float(np.mean([r["got"] is None for r in rs])), "例": rs[:9]}
        print(name, out[name]["正解"], out[name]["答えなかった"], flush=True)
    (ROOT / "results" / "v9_ring.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
