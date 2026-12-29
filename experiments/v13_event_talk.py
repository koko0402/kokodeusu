"""箱庭で見聞きした出来事について話せるか：「誰が？」「なんで？」に文で答え、自分から一言足す。

    python experiments/v13_event_talk.py

1日に4つの場面を見聞きする。場面は「わけ → 出来事 → そのあと」の3文でできている。
  ほしい   「ニア が パン を 欲しがっ て い まし た 。」→「ネオ が ニア に パン を 渡し まし た 。」→「ニア が ネオ に お礼 を 言い まし た 。」
  おなか   「ノヴァ が おなか を すかせ て い まし た 。」→「ノヴァ が りんご を 食べ まし た 。」→「ノヴァ が 元気 に なり まし た 。」
  雨       「母 が 雨 に 濡れ て い まし た 。」→「父 が 母 に 傘 を 貸し まし た 。」→「母 が 父 に お礼 を 言い まし た 。」
まわりの人が、ときどきその日の場面について質問して答えるのも聞く（答えの話し方を覚える材料）。
その日の終わりに、その日の場面について聞く。
  誰が？ 「誰 が ニア に パン を 渡し た の ？」→ 出来事の文で答える
  誰に？ 何を？ も同じ
  なんで？「なんで ネオ が ニア に パン を 渡し た の ？」→「ニア が パン を 欲しがっ て い た から です 。」
  答えたあと、自分から一言：「ニア が ネオ に お礼 を 言い まし た 。」（その出来事のあとに起きたこと）
試す日（1, 2, 4, 8, 16日目）ごとに、その日の場面への答えを採点する。乱数3通り。
比べるもの：全部あり／出来事どうしのつながりなし／質問の種類を文法に入れない／言葉の集まりとして覚える
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
PEOPLE = ["ノヴァ", "ニア", "ネオ", "シェエ", "母", "父"]
THINGS = ["本", "パン", "コップ", "花", "手紙", "写真"]
FOODS = ["パン", "りんご", "おにぎり"]
FUNC = ["が", "に", "を", "と", "まし", "た", "て", "い", "から", "です", "の", "？", "。"]
CONDS = {"全部あり": {}, "夜に記憶が薄れない": {"fade": 1.0}, "出来事のつながりなし": {"chain": False}, "質問の種類を文法に入れない": {"ctx": False},
         "言葉の集まりとして覚える": {"binding": False}}
S = str.split


PLACES = ["公園", "学校", "駅"]


def scene(rng, n_kind=3):
    k = rng.integers(n_kind)
    a, b = rng.choice(PEOPLE, 2, replace=False)
    if k == 0:
        c = rng.choice(THINGS)
        sents = [S(f"{b} が {c} を 欲しがっ て い まし た 。"), S(f"{a} が {b} に {c} を 渡し まし た 。"),
                 S(f"{b} が {a} に お礼 を 言い まし た 。")]
        qs = [("誰", S(f"誰 が {b} に {c} を 渡し た の ？"), a, "が"), ("誰", S(f"{a} が 誰 に {c} を 渡し た の ？"), b, "に"),
              ("何", S(f"{a} が {b} に 何 を 渡し た の ？"), c, "を"),
              ("なんで", S(f"なんで {a} が {b} に {c} を 渡し た の ？"), S(f"{b} が {c} を 欲しがっ て い た から です 。"), None)]
    elif k == 1:
        c = rng.choice(FOODS)
        sents = [S(f"{a} が おなか を すかせ て い まし た 。"), S(f"{a} が {c} を 食べ まし た 。"), S(f"{a} が 元気 に なり まし た 。")]
        qs = [("誰", S(f"誰 が {c} を 食べ た の ？"), a, "が"), ("何", S(f"{a} が 何 を 食べ た の ？"), c, "を"),
              ("なんで", S(f"なんで {a} が {c} を 食べ た の ？"), S(f"{a} が おなか を すかせ て い た から です 。"), None)]
    elif k == 3:                       # 話題を広げるときに足す：出かける
        p = rng.choice(PLACES)
        sents = [S(f"{b} が {a} を 誘っ て い まし た 。"), S(f"{a} が {b} と {p} に 行き まし た 。"), S(f"{a} が {b} と 遊び まし た 。")]
        qs = [("誰", S(f"誰 が {b} と {p} に 行っ た の ？"), a, "が"), ("誰", S(f"{a} が 誰 と {p} に 行っ た の ？"), b, "と"),
              ("どこ", S(f"{a} が {b} と どこ に 行っ た の ？"), p, "に"),
              ("なんで", S(f"なんで {a} が {b} と {p} に 行っ た の ？"), S(f"{b} が {a} を 誘っ て い た から です 。"), None)]
    else:
        sents = [S(f"{b} が 雨 に 濡れ て い まし た 。"), S(f"{a} が {b} に 傘 を 貸し まし た 。"), S(f"{b} が {a} に お礼 を 言い まし た 。")]
        qs = [("誰", S(f"誰 が {b} に 傘 を 貸し た の ？"), a, "が"), ("誰", S(f"{a} が 誰 に 傘 を 貸し た の ？"), b, "に"),
              ("なんで", S(f"なんで {a} が {b} に 傘 を 貸し た の ？"), S(f"{b} が 雨 に 濡れ て い た から です 。"), None)]
    return sents, qs


def has(seq, a, b):
    return any(seq[t] == a and seq[t + 1] == b for t in range(len(seq) - 1))


def free_ok(said, target):
    """語順は違ってもよい：「語＋つなぎの語」の組がすべてそろい、長さが同じで、最後（た 。 など）が同じ。
    日本語は「ニアが駅にノヴァと行きました」のように、が・に・と の順を入れ替えても正しい。"""
    from collections import Counter
    pairs = lambda t: Counter((w, f) for w, f in zip(t, t[1:]) if w not in FUNC and f in FUNC)
    return len(said) == len(target) and said[-2:] == target[-2:] and pairs(said) == pairs(target)


def run(args):
    from brain.core.eventtalk import EventTalker
    seed, days, test_days, widen, only = args
    content = sorted(set(PEOPLE + THINGS + FOODS + ["欲しがっ", "渡し", "お礼", "言い", "おなか", "すかせ", "食べ", "元気",
                                                    "なり", "雨", "濡れ", "傘", "貸し", "誰", "何", "なんで", "どこ",
                                                    "行き", "遊び", "誘っ"] + PLACES))
    out = []
    for cname, kw in CONDS.items():
        if only and cname not in only:
            continue
        rng = np.random.default_rng(seed)
        bot = EventTalker(content, FUNC, seed=seed, lemma={"行っ": "行き"}, **kw)
        for day in range(1, days + 1):
            today = [scene(rng, 4 if widen and day > widen else 3) for _ in range(4)]
            for sents, qs in today:
                for i, s in enumerate(sents):
                    bot.hear(s, new_scene=i == 0)
                # まわりの人のやりとりを1つ聞く（答えは、出来事の文か、わけの文＋から です）
                kind, q, ans, p = qs[int(rng.integers(len(qs)))]
                bot.overhear(q, ans if kind == "なんで" else sents[1])
            if day not in test_days:
                bot.sleep()
                continue
            for sents, qs in today:
                for kind, q, ans, p in qs:
                    said, more = bot.answer(q)
                    r = {"cond": cname, "day": day, "kind": kind, "topic": 3 if "行き" in sents[1] else 0, "q": "".join(q), "said": "".join(said), "more": "".join(more)}
                    if kind == "なんで":
                        r["role_ok"] = said == ans
                        r["sent_ok"] = said == ans
                        r["free_ok"] = free_ok(said, ans)
                    else:
                        r["role_ok"] = has(said, ans, p)
                        r["sent_ok"] = said == sents[1]
                        r["free_ok"] = free_ok(said, sents[1])
                        r["more_ok"] = more == sents[2]
                    r["new"] = said != sents[1] if kind == "なんで" else False
                    out.append(r)
            bot.sleep()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--widen", type=int, default=0, help="この日のあとから「出かける」場面を足す（0なら足さない）")
    ap.add_argument("--out", default="v13_event_talk.json")
    ap.add_argument("--only", default="", help="試す条件をカンマ区切りで（空なら全部）")
    a = ap.parse_args()
    test_days = [d for d in (1, 2, 4, 8, 16, 32) if d <= a.days]
    if a.widen:
        test_days = sorted(set(test_days) | {a.widen + 1, a.widen + 2, a.widen + 4, a.widen + 8} & set(range(1, a.days + 1)))
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [r for rs in ex.map(run, [(s, a.days, test_days, a.widen, [x for x in a.only.split(",") if x]) for s in range(a.seeds)]) for r in rs]
    print(f"{time.time() - t:.0f}秒")
    summ = {}
    for c in [c for c in CONDS if any(r["cond"] == c for r in res)]:
        summ[c] = {}
        for d in test_days:
            rs = [r for r in res if r["cond"] == c and r["day"] == d]
            g = lambda key, kinds: float(np.mean([r[key] for r in rs if r["kind"] in kinds and key in r])) if rs else 0.0
            summ[c][d] = {"聞かれた役を正しく答えた（誰・何・どこ）": g("role_ok", ("誰", "何", "どこ")),
                          "答えの文がまったく正しい（誰・何・どこ）": g("sent_ok", ("誰", "何", "どこ")),
                          "語順は違っても正しい文（誰・何・どこ）": g("free_ok", ("誰", "何", "どこ")),
                          "なんで？に正しい文で答えた": g("sent_ok", ("なんで",)),
                          "自分から足した一言が正しい": g("more_ok", ("誰", "何", "どこ")),
                          "広げた話題（出かける）の答えの文が正しい": float(np.mean([r["sent_ok"] for r in rs if r.get("topic") == 3])) if any(r.get("topic") == 3 for r in rs) else None,
                          "広げた話題（出かける）：語順は違っても正しい": float(np.mean([r["free_ok"] for r in rs if r.get("topic") == 3])) if any(r.get("topic") == 3 for r in rs) else None,
                          "前からの話題の答えの文が正しい": float(np.mean([r["sent_ok"] for r in rs if r.get("topic") != 3]))}
        print(c)
        for d in test_days:
            print(f"  {d:2d}日目", {k: f"{v*100:.0f}%" for k, v in summ[c][d].items() if v is not None})
    for r in [r for r in res if r["cond"] == "全部あり" and r["day"] == test_days[-1]][:16]:
        print(r["q"], "→", r["said"], "／", r["more"])
    (R / a.out).write_text(json.dumps({"まとめ": summ, "例": [r for r in res if r["day"] == test_days[-1]][:80]},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
