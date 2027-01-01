"""実験E15：言葉の順番の回路（H25）で、言いたい言葉の集まりを文に並べられるか。

data/sentences.txt の文（助詞つき、107文）を5つに分け、4つで順番を学び、残り1つで試す（交差検証）。
試す文の中身の言葉（助詞などを除く）をばらばらにして渡し、文に並べ直させる。
比べるもの
  ・いまの話し方：舞台で燃えた順に中身の言葉を並べるだけ（ここでは、ばらばらの順）
  ・H25：学んだ結合で、助詞を入れながら並べる
指標
  ・文の中の隣り合う2語の組が、学んだ文の中に出てきたものだった割合（文として自然か）
  ・元の文とまったく同じになった割合
  ・元の文と助詞が同じだった割合（中身の言葉の並びが同じ文だけで数える）
そのあと、1日のデモで実際に話しかけた言葉の並び（E12・E14）を文にして並べる。

    python experiments/e15_language.py
"""

from __future__ import annotations

import json

import numpy as np

import common as C
from brain.core.language import BOS, EOS, FUNC, LangConfig, LanguageArea


def bigram_ok(seq, big):
    s = [BOS] + seq + [EOS]
    return float(np.mean([(a, b) in big for a, b in zip(s, s[1:])]))


def trigram_ok(seq, tri):
    s = [BOS, BOS] + seq + [EOS]
    return float(np.mean([(a, b, c) in tri for a, b, c in zip(s, s[1:], s[2:])]))


def dup_particle(seq):
    """「猫 が 魚 が」のように、同じ助詞が1語おきにくり返された箇所があるか。"""
    return any(a == c and a in FUNC for a, c in zip(seq, seq[2:]))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--order2", action="store_true", help="H27：2語前からのつながりも学ぶ")
    ap.add_argument("--beta2", type=float, default=1.0)
    ap.add_argument("--classes", type=int, default=0, help="H27b：中身の言葉の種類の数")
    ap.add_argument("--backoff", type=float, default=0.02)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--no-demo", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    mk = lambda seed: LangConfig(seed=seed, order2=args.order2, beta2=args.beta2,
                                  classes=args.classes, backoff=args.backoff)
    S = C.load_episodes(C.ROOT / "data" / "sentences.txt")
    out = {"seeds": []}
    examples = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(S))
        folds = np.array_split(idx, 5)
        rows = []
        for f in range(5):
            test = [S[i] for i in folds[f]]
            train = [S[i] for g in range(5) if g != f for i in folds[g]]
            big = {(a, b) for s in train for a, b in zip([BOS] + s, s + [EOS])}
            tri = {(a, b, c) for s in train for a, b, c in zip([BOS, BOS] + s, [BOS] + s + [EOS], s + [EOS, EOS])}
            la = LanguageArea(train, extra_words=[w for s in S for w in s], cfg=mk(seed))
            la.function_words = FUNC
            la.learn(train, 3)
            for s in test:
                cw = [w for w in s if w not in FUNC]
                sh = list(rng.permutation(cw))
                gen = la.decode(sh)
                same_content = [w for w in gen if w not in FUNC] == cw
                rows.append({"sent": " ".join(s), "input": " ".join(sh), "gen": " ".join(gen),
                             "bigram_base": bigram_ok(sh, big), "bigram_h25": bigram_ok(gen, big),
                             "trigram": trigram_ok(gen, tri), "dup_particle": dup_particle(gen),
                             "exact": gen == s, "same_content_order": same_content,
                             "particles_match": same_content and gen == s,
                             "has_function_word": any(w in FUNC for w in gen),
                             "covers": set(cw) <= set(gen)})
        summ = {k: float(np.mean([r[k] for r in rows])) for k in
                ("bigram_base", "bigram_h25", "trigram", "dup_particle", "exact", "same_content_order",
                 "has_function_word", "covers")}
        sc = [r for r in rows if r["same_content_order"]]
        summ["particles_match_given_order"] = float(np.mean([r["exact"] for r in sc])) if sc else None
        out["seeds"].append({"seed": seed, "summary": summ, "rows": rows})
        print(f"個体 {seed}: 隣り合う2語が自然 いま {summ['bigram_base']:.0%} → H25 {summ['bigram_h25']:.0%}、"
              f"元の文と同じ {summ['exact']:.0%}、中身の並びが同じ文で助詞も同じ {summ['particles_match_given_order']:.0%}、"
              f"助詞が入った {summ['has_function_word']:.0%}、3語の並びが自然 {summ['trigram']:.0%}、"
              f"助詞の重なり {summ['dup_particle']:.0%}、言いたい言葉を全部使った {summ['covers']:.0%}", flush=True)
        if seed == 0:
            examples = rows[:12]
    if args.no_demo:
        (C.ROOT / "results" / f"e15_language{args.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    # 1日のデモで実際に話しかけた言葉を文にする（全部の文で学んだ言語野）
    vocab = {w for e in C.load_episodes(C.ROOT / "data" / "experiences_plus.txt") for w in e}
    from days import load_days
    vocab |= {w for d in load_days(C.ROOT / "data" / "days.txt") for e in d for w in e}
    la = LanguageArea(S, extra_words=sorted(vocab), cfg=mk(0))
    la.function_words = FUNC
    la.learn(S, 3)
    said = []
    for f in sorted((C.ROOT / "results").glob("e5_day_seed*_plus_np6_fix_int50.json")) + \
            sorted((C.ROOT / "results").glob("e14_days_seed*_down.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if "utterances" in d:
            said += [u["words"] for u in d["utterances"] if u["aloud"]]
        else:
            said += [a[1].split() for x in d["days"] for a in x["aloud"]]
    seen, demo = set(), []
    for w in said:
        k = " ".join(w)
        if k in seen:
            continue
        seen.add(k)
        demo.append({"words": k, "sentence": " ".join(la.decode(w))})
    for x in demo[:20]:
        print(f"  「{x['words']}」 → 「{x['sentence']}」")
    out["examples"] = examples
    out["demo"] = demo
    (C.ROOT / "results" / f"e15_language{args.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
