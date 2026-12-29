"""アプリの個体と同じ育て方（ふつうの会話＋「何考えてるの?」＋独り言の文）で、
独り言の文を足しても、ほかの会話が崩れないかを測る。

    python app/tools/mixed_sentence_test.py --seeds 0 1 2

測るもの
  ・ふつうの会話：first_words.txt の返事を一字一句返せた割合（独り言の文を教える前と後）
  ・考え→1語：「何考えてるの?」に考えている概念で答えた割合（前と後）
  ・独り言（聞かせていない組）：話題を言い始めにして「もの は ようす。」を一字一句作れた割合
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP.parent))
from amadeus import corpus  # noqa: E402
from amadeus.brain import Brain, BrainConfig  # noqa: E402
from amadeus.tokenizer import tokenize  # noqa: E402
from core.sentences import CUE, make_pairs, sentence  # noqa: E402


def teach(b, pairs, rng, reps=5):
    for _ in range(reps):
        for i in rng.permutation(len(pairs)):
            h, r, e = pairs[i]
            b.teach(h, r, emotion=e or None, store=False)


def measure(b, talk, th):
    normal = [b.respond(h)[0] == r for h, r, e in talk if h and not e]
    concepts = sorted({r[-1].strip("。….") for h, r, _ in th})
    one = [b.respond(["何考えてるの?"], thought=b.thought_gain([c], 1.5))[0] == tokenize(f"……{c}。")
           for c in concepts]
    return round(float(np.mean(normal)), 3), round(float(np.mean(one)), 3)


def run(seed: int, method: str, n: int = 3000, bias: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    talk = [(h, r, (e[0] if e else None)) for h, r, *e in corpus.load(APP / "data" / "first_words.txt")]
    th = [(h, r, None) for h, r, *_ in corpus.load(APP / "data" / "thoughts.txt")]
    pairs = make_pairs()
    order = rng.permutation(len(pairs))
    n_train = int(len(pairs) * 0.7)
    train = [pairs[i] for i in order[:n_train]]
    test = [pairs[i] for i in order[n_train:]]
    b = Brain(BrainConfig(seed=seed, n=n))
    teach(b, talk + th, rng)
    before = measure(b, talk, th)
    if method == "sequence":
        # 文脈と結びつけず、ことばの並びだけを覚える
        for _ in range(5):
            for i in rng.permutation(len(train)):
                n, a = train[i]
                b.learn_sequence(sentence(n, a))
        outs = [b.respond([], thought=b.thought_gain([n, a], 1.5), thought_mode="sequence", prefix=[n],
                          context=False, bias_mv=bias)[0] for n, a in test]
    else:
        # 合図「<思う>」を文脈にして、ふつうの会話と同じように教える
        # （cue_noend：「終わり」だけは合図と結びつけない）
        for _ in range(5):
            for i in rng.permutation(len(train)):
                n, a = train[i]
                b.teach([CUE], sentence(n, a), store=False, end_context=(method != "cue_noend"))
        outs = [b.respond([CUE], thought=b.thought_gain([n, a], 1.5), thought_mode="sequence", prefix=[n])[0]
                for n, a in test]
    after = measure(b, talk, th)
    novel = round(float(np.mean([o == sentence(n, a) for o, (n, a) in zip(outs, test)])), 3)
    res = {"ふつうの会話（前→後）": [before[0], after[0]], "考え→1語（前→後）": [before[1], after[1]],
           "独り言・聞かせていない組": novel}
    print(f"  seed {seed}: {json.dumps(res, ensure_ascii=False)}", file=sys.stderr)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--method", default="sequence", help="sequence：並びだけ覚える / cue：合図を文脈にして教える / cue_noend：合図を文脈にし、「終わり」だけは結びつけない")
    ap.add_argument("--n", type=int, default=3000, help="ことばの回路のニューロン数")
    ap.add_argument("--bias", type=float, default=0.0, help="独り言のときの「話そうとする構え」[mV]")
    a = ap.parse_args()
    print(json.dumps({s: run(s, a.method, a.n, a.bias) for s in a.seeds}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
