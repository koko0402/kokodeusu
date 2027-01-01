"""実験E18：並べ方をスパイクの回路だけで決められるか（H28）。

E15 の decode() は、学んだ結合の表から、言いたい言葉を全部通る並べ方を式で探していた。
H28 の speak() は、いまの言葉の集団を燃やし、学んだ結合の電流と「言いたい」電流の押し合いで、
その場で一番多く発火した言葉を次の言葉にする（先の見込みは計算しない）。
  1. 学んだ文（学習に使った文）の中身の言葉をばらばらにして、元に戻せるかで、電流の強さを選ぶ
  2. E15 と同じ5分割の交差検証で、学んでいない文を並べさせ、decode() と比べる

    python experiments/e18_speak.py
"""

from __future__ import annotations

import json

import numpy as np

import common as C
from brain.core.language import BOS, EOS, FUNC, LangConfig, LanguageArea
from e15_language import bigram_ok, dup_particle, trigram_ok


def score(la, sents, fn, rng):
    r = []
    for s in sents:
        cw = [w for w in s if w not in FUNC]
        sh = list(rng.permutation(cw))
        g = fn(sh)
        r.append((g == s, set(cw) <= set(g), any(w in FUNC for w in g), g))
    return r


def main() -> None:
    S = C.load_episodes(C.ROOT / "data" / "sentences.txt")
    out = {}
    # 1. 電流の強さは、学んだ文（個体0、40文）を元に戻せるかで選んだ（結果は README の E18）。
    #    結合 100・言いたい 16 mV のとき、1回で言う版 42%、8回言ってみて選ぶ版（ゆらぎ 2.0）50%、式の探索 90%
    best = {"w_gain": 100, "intent_mv": 16}
    out["best"] = best
    # 2. 交差検証
    out["seeds"] = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(S))
        folds = np.array_split(idx, 5)
        rows = []
        for f in range(5):
            test = [S[i] for i in folds[f]]
            train = [S[i] for g in range(5) if g != f for i in folds[g]]
            big = {(a, b) for s in train for a, b in zip([BOS] + s, s + [EOS])}
            tri = {(a, b, c) for s in train for a, b, c in zip([BOS, BOS] + s, [BOS] + s + [EOS], s + [EOS, EOS])}
            la = LanguageArea(train, extra_words=[w for s in S for w in s], cfg=LangConfig(seed=seed, order2=True))
            la.function_words = FUNC
            la.learn(train, 3)
            for s in test:
                cw = [w for w in s if w not in FUNC]
                sh = list(rng.permutation(cw))
                gd = la.decode(sh)
                gs = la.speak(sh, intent_mv=best["intent_mv"], w_gain=best["w_gain"], noise=0.3, rng_seed=1)
                gb = la.speak_best(sh, intent_mv=best["intent_mv"], w_gain=best["w_gain"], noise=2.0)
                rows.append({"sent": " ".join(s), "decode": " ".join(gd), "speak": " ".join(gs), "best": " ".join(gb),
                             **{f"{k}_{n}": v for n, g in (("decode", gd), ("speak", gs), ("best", gb)) for k, v in
                                (("bigram", bigram_ok(g, big)), ("trigram", trigram_ok(g, tri)),
                                 ("exact", g == s), ("covers", set(cw) <= set(g)),
                                 ("func", any(w in FUNC for w in g)), ("dup", dup_particle(g)))}})
        summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("sent", "decode", "speak", "best")}
        out["seeds"].append({"seed": seed, "summary": summ, "rows": rows})
        print(f"個体 {seed}: " + "、".join(f"{k} {v:.0%}" for k, v in summ.items()), flush=True)
    (C.ROOT / "results" / "e18_speak.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
