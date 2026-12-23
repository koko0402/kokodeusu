"""第3版・1段目の測定。学習に使っていない会話400本で調べる。

    python experiments/v3_eval.py

1. 分かっているか（10択）
   相手の発言のあとに、人が本当に返した発言と、ほかの会話から取ってきた9つを並べ、
   脳が本当の返事をいちばん「合う」と選べるか。でたらめなら10%。
2. 返事
   脳が自分で返事をする。手本の返事との中身の語の重なり、言い回しの種類、
   「そうですね」のようなどこでも言える返事の割合、組み立てた文か思い出した文かを数える。
   条件：全部あり／記憶なし（組み立てだけ）／組み立てなし（思い出しだけ）。
3. 目で見る用の表（返事の出どころを隠して並べる）を results/v3_blind.tsv に書く。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import MimicBrain, gist_from  # noqa: E402
from experiments.v3_stage1 import MODEL, ctx, load_corpus, pairs  # noqa: E402

OUT = ROOT / "results" / "v3_stage1_eval.json"


def compute_prior(brain, utts, P, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    acc = np.zeros(brain.voc.n)
    for r in P[rng.choice(len(P), n, replace=False)]:
        acc += brain.pred.predict(*ctx(utts, r))
    return (acc / n).astype(np.float32)


def overlap_score(heard, sent):
    a, b = set(heard.tolist()), set(sent.tolist())
    return len(a & b) / np.sqrt(len(b) + 1)


def ten_choice(brain, utts, T, rng, n=600, weights=None, primes=None):
    """本当の返事を10個の中から選べた割合。点数ごと・重なりだけ・でたらめ(10%)。"""
    hit = Counter()
    rows = T[rng.choice(len(T), n, replace=False)]
    pool = T[:, 3]
    primes = primes if primes is not None else [brain.prime]
    keep = brain.prime
    for r in rows:
        heard, mine, before = ctx(utts, r)
        others = rng.choice(pool[pool != r[3]], 9, replace=False)
        cands = [utts[r[3]]] + [utts[o] for o in others]
        for pr in primes:
            brain.prime = pr
            p = brain.expect(heard, mine, before)
            gist = gist_from(p)
            parts = np.array([brain.score(p, gist, heard, c, parts=True)[1:] for c in cands])
            for name, w in (weights or {}).items():
                hit[(pr, name)] += int(np.argmax(parts @ np.array(w)) == 0)
            hit[(pr, "予想だけ")] += int(np.argmax(parts[:, 0]) == 0)
        hit["語の重なりだけ"] += int(np.argmax([overlap_score(heard, c) for c in cands]) == 0)
    brain.prime = keep
    return {k: v / n for k, v in hit.items()}


def f1(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    if not a or not b:
        return 0.0
    c = len(a & b)
    if c == 0:
        return 0.0
    pr, rc = c / len(a), c / len(b)
    return 2 * pr * rc / (pr + rc)


def replies(brain, utts, T, rng, n=200, **kw):
    rows = T[np.random.default_rng(7).choice(len(T), n, replace=False)]
    out = []
    for r in rows:
        heard, mine, before = ctx(utts, r)
        s, route, _ = brain.reply(heard, mine, before, rng=rng, **kw)
        out.append((r, np.array(s, np.int64), route))
    return out


def summarize(brain, utts, res, generic):
    voc = brain.voc
    f = [f1(voc.content(s), voc.content(utts[r[3]])) for r, s, _ in res]
    texts = [brain.text(s) for _, s, _ in res]
    toks = [w for _, s, _ in res for w in s]
    bi = [tuple(s[i:i + 2]) for _, s, _ in res for i in range(len(s) - 1)]
    return {
        "中身の重なり": float(np.mean(f)),
        "決まり文句の割合": float(np.mean([t in generic for t in texts])),
        "言い回しの種類": len(set(texts)) / len(texts),
        "語の種類": len(set(toks)) / max(1, len(toks)),
        "2語の種類": len(set(bi)) / max(1, len(bi)),
        "組み立てた文の割合": float(np.mean([rt == "組み立て" for _, _, rt in res])),
        "平均の長さ": float(np.mean([len(s) for _, s, _ in res])),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    q = 0.15 if a.quick else 1.0
    words, utts, dlg, test = load_corpus()
    brain = MimicBrain.load(a.model)
    Ptr = pairs(utts, dlg, ~test)
    T = pairs(utts, dlg, test)
    if brain.prior is None:
        brain.prior = compute_prior(brain, utts, Ptr)
    # 点数の重みを、学習に使った会話の一部で決める（試験の会話は使わない）
    grid = {f"{a},{b},{c}": (a, b, c) for a in (0.5, 1.0, 2.0) for b in (0.0, 0.3, 1.0) for c in (0.0, 0.5, 1.0)}
    tune = ten_choice(brain, utts, Ptr, np.random.default_rng(1), n=int(400 * q), weights=grid,
                      primes=[0.0, 0.2, 0.4, 0.6])
    best_pr, best = max((k for k in tune if isinstance(k, tuple) and k[1] in grid), key=lambda k: tune[k])
    brain.w_fit, brain.w_ease, brain.w_gain = grid[best]
    brain.prime = best_pr
    print("点数の重み:", best, "名残", best_pr, f"(練習側の10択 {tune[(best_pr, best)]:.1%})")
    brain.save(a.model)
    res = {"重み": best, "名残": best_pr}
    t10 = ten_choice(brain, utts, T, np.random.default_rng(2), n=int(600 * q), weights={"脳の点数": grid[best]},
                     primes=[0.0, best_pr])
    res["10択"] = {("名残なし " if isinstance(k, tuple) and k[0] == 0 else "") + (k[1] if isinstance(k, tuple) else k): v
                  for k, v in t10.items()}
    print("10択:", res["10択"])
    counts = Counter(brain.text(u) for u in utts[:200000])
    generic = {t for t, _ in counts.most_common(30)}
    rng = np.random.default_rng(3)
    conds = {"全部あり": {}, "記憶なし": {"use_mem": False}, "組み立てなし": {"use_gen": False}}
    res["返事"] = {}
    outs = {}
    for name, kw in conds.items():
        outs[name] = replies(brain, utts, T, rng, n=max(60, int(200 * q)), **kw)
        res["返事"][name] = summarize(brain, utts, outs[name], generic)
        print(name, res["返事"][name])
    # 人の返事そのもの（ものさしの上限の目安）
    human = [(r, utts[r[3]], "人") for r, _, _ in outs["全部あり"]]
    res["返事"]["人の返事"] = summarize(brain, utts, human, generic)
    # 目で見る用：出どころを隠して並べる
    order = np.random.default_rng(5)
    lines = ["番号\t相手の発言\t返事\t(出どころは v3_blind_key.tsv)"]
    key = ["番号\t出どころ"]
    k = 0
    rand_rows = T[order.choice(len(T), 60, replace=False)]
    for i, (r, s, _) in enumerate(outs["全部あり"][:60]):
        opts = [("脳", brain.text(s)), ("人", brain.text(utts[r[3]])), ("でたらめ", brain.text(utts[rand_rows[i][3]]))]
        for j in order.permutation(3):
            lines.append(f"{k}\t{brain.text(utts[r[0]])}\t{opts[j][1]}")
            key.append(f"{k}\t{opts[j][0]}")
            k += 1
    (ROOT / "results" / "v3_blind.tsv").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "results" / "v3_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")
    ex = []
    for r, s, rt in outs["全部あり"][:40]:
        ex.append({"相手": brain.text(utts[r[0]]), "脳": brain.text(s), "出どころ": rt, "人": brain.text(utts[r[3]])})
    res["例"] = ex
    if a.quick:
        return
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("保存:", OUT)


if __name__ == "__main__":
    main()
