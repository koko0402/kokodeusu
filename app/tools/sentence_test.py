"""考えを自分で文にできるかを測る（教えていない組み合わせの文を作れるか）。

    python app/tools/sentence_test.py --seeds 0 1 2

考え方
  経験ファイルで一緒に出てくる「もの」と「ようす」の組から「猫はかわいい。」のような文を作り、
  7割だけを独り言として聞かせる（ことばの順番の結合 W が育つ）。
  残り3割の組（例：「海は冷たい。」）は一度も聞かせない。
  考えの舞台で「海」と「冷たい」が燃えている状態を、考えによる増幅としてことばの回路に与え、
  「海 / は / 冷たい。」と言えるかを見る。言えたら、覚えた文を返したのではなく、
  覚えた語順（もの → は → ようす）に、いま考えていることを当てはめて文を作ったことになる。

測るもの
  ・聞かせた組：その文を一字一句言えた
  ・聞かせていない組：その文を一字一句言えた（新しい文を作れた）
  ・聞かせていない組：「もの は ようす。」の形にはなった（中身は違っても文の形）
  ・考えによる増幅なし：どの文になるか（偶然の基準）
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
from amadeus.brain import Brain, BrainConfig  # noqa: E402
from amadeus.tokenizer import join  # noqa: E402
MODE = "sequence"
from core.sentences import CUE, NOUNS, ADJECTIVES, make_pairs, sentence  # noqa: E402


def heard_for(n: str, a: str) -> list[str]:
    if MODE == "words":
        return [CUE, n, a + "。"]
    return [CUE]


def run(seed: int, gain: float, reps: int) -> dict:
    rng = np.random.default_rng(seed)
    pairs = make_pairs()
    order = rng.permutation(len(pairs))
    n_train = int(len(pairs) * 0.7)
    train = [pairs[i] for i in order[:n_train]]
    test = [pairs[i] for i in order[n_train:]]
    b = Brain(BrainConfig(seed=seed))
    for _ in range(reps):
        for i in rng.permutation(len(train)):
            n, a = train[i]
            b.teach(heard_for(n, a), sentence(n, a), store=False)

    def say(n, a, g):
        if MODE == "words":
            # 舞台で燃えている概念そのものを、ことばの回路の文脈として渡す
            heard = heard_for(n, a) if g > 0 else [CUE]
            return b.respond(heard)[0]
        if MODE == "topic":
            # 話題（舞台でいちばん強い「もの」）を言い始めにし、続きは考えで増幅した順番の結合で作る
            return b.respond([CUE], thought=b.thought_gain([n, a], g), thought_mode="sequence", prefix=[n])[0]
        return b.respond([CUE], thought=b.thought_gain([n, a], g), thought_mode=MODE)[0]

    def shape(r):
        return len(r) == 3 and r[0] in NOUNS and r[1] == "は" and r[2].rstrip("。") in ADJECTIVES

    res = {}
    for name, group in (("聞かせた組", train), ("聞かせていない組", test)):
        outs = [say(n, a, gain) for n, a in group]
        res[name] = {
            "一字一句": round(float(np.mean([o == sentence(n, a) for o, (n, a) in zip(outs, group)])), 3),
            "文の形": round(float(np.mean([shape(o) for o in outs])), 3),
        }
    outs = [say(n, a, 0.0) for n, a in test]
    res["増幅なし（聞かせていない組）"] = {
        "一字一句": round(float(np.mean([o == sentence(n, a) for o, (n, a) in zip(outs, test)])), 3),
        "文の形": round(float(np.mean([shape(o) for o in outs])), 3)}
    res["例"] = [f"{n}+{a} → {join(say(n, a, gain))}" for n, a in test[:8]]
    res["組の数"] = {"聞かせた": len(train), "聞かせていない": len(test)}
    print(f"  seed {seed}: {json.dumps(res, ensure_ascii=False)}", file=sys.stderr)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gain", type=float, default=1.5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--mode", default="sequence", help="context：文脈の入力を増幅 / sequence：順番の結合の入力を増幅 / words：燃えている概念を文脈として渡す / topic：話題を言い始めにする")
    a = ap.parse_args()
    global MODE
    MODE = a.mode
    res = {s: run(s, a.gain, a.reps) for s in a.seeds}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
