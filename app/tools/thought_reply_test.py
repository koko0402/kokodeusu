"""「何考えてるの?」に、考えの舞台で燃えている概念で答えられるかを測る。

    python app/tools/thought_reply_test.py --seeds 0 1 2

手順
  1. 新しいことばの回路に first_words.txt と thoughts.txt を5回ずつ聞かせる
  2. 「考えによる増幅」の強さを変えながら、次を測る
     ・1つ考え：概念1つを考えているとき、「何考えてるの?」に「……<その概念>。」と一字一句答えたか
     ・3つ考え：3つ同時に考えているとき（舞台では数個が一緒に燃える）、そのどれかで一字一句答えたか
     ・ふつうの会話：first_words.txt の返事を一字一句返せた割合（考えの増幅がかかっていても崩れないか）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from amadeus import corpus  # noqa: E402
from amadeus.brain import Brain, BrainConfig  # noqa: E402
from amadeus.tokenizer import tokenize  # noqa: E402

QUESTIONS = ["何考えてるの?", "何考えてた?"]


def run(seed: int, gains: list[float]) -> dict:
    rng = np.random.default_rng(seed)
    b = Brain(BrainConfig(seed=seed))
    talk = corpus.load(APP / "data" / "first_words.txt")
    th = corpus.load(APP / "data" / "thoughts.txt")
    pairs = talk + th
    for rep in range(5):
        for i in rng.permutation(len(pairs)):
            h, r, *e = pairs[i]
            b.teach(h, r, emotion=(e[0] if e else None) or None, store=False)
    concepts = sorted({r[-1].strip("。….") for h, r, *_ in th})
    full = {c: tokenize(f"……{c}。") for c in concepts}
    out = {}
    for g in gains:
        one = [b.respond([q], thought=b.thought_gain([c], g))[0] == full[c]
               for c in concepts for q in QUESTIONS]
        three = []
        for k in range(48):
            cs = list(rng.choice(concepts, 3, replace=False))
            r = b.respond([QUESTIONS[k % 2]], thought=b.thought_gain(cs, g))[0]
            three.append(any(r[:1] == full[c] for c in cs))
        normal = []
        for h, r, *e in talk:
            if not h or (e and e[0]):   # 自分から話す行・感情つきの行は除く
                continue
            cs = list(rng.choice(concepts, 3, replace=False))
            normal.append(b.respond(h, thought=b.thought_gain(cs, g))[0] == r)
        out[str(g)] = {"1つ考え": round(float(np.mean(one)), 3), "3つ考え": round(float(np.mean(three)), 3),
                       "ふつうの会話": round(float(np.mean(normal)), 3)}
        print(f"  seed {seed} 強さ {g}: {out[str(g)]}", file=sys.stderr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gains", type=float, nargs="+", default=[0.0, 0.5, 1.5, 3.0])
    a = ap.parse_args()
    res = {s: run(s, a.gains) for s in a.seeds}
    avg = {g: {k: round(float(np.mean([res[s][g][k] for s in a.seeds])), 3) for k in res[a.seeds[0]][g]}
           for g in res[a.seeds[0]]}
    n = len({r[-1] for h, r, *_ in corpus.load(APP / "data" / "thoughts.txt")})
    print(json.dumps({"偶然（1つ考え）": round(1 / n, 3), "偶然（3つ考え）": round(3 / n, 3),
                      "強さごとの平均": avg, "乱数ごと": res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
