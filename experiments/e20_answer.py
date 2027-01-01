"""実験E20：聞かれたことに、自分の記憶から答えられるか（H32、3個体）。

経験ファイル（experiences_plus.txt）の4語以上の出来事から、最初の2語を手がかりにして「何？」と聞く。
  ・いまの返事：聞いた言葉を経験として聞かせ、次に口に出したひと言を返事にする（live.py と同じ）
  ・H32：聞いた言葉で思い出しの回路を押し、いちばん燃えた2概念を答えにして文にする
答えの言葉（聞いた言葉と体の状態の言葉を除く中身の言葉）が、
  ・同じ出来事の残りの言葉だったか（その出来事の答え）
  ・聞いた2語の両方と、どれかの出来事で一緒に経験したことがあるか（記憶に合う答え）
を数える。でたらめに2概念を選んだときとも比べる。

    KOKO_ASSOC=plus KOKO_CFG='{"w_cg":1.5}' python experiments/e20_answer.py
"""

from __future__ import annotations

import json
import os

import numpy as np

import common as C
from brain.core.agent import BODY_WORDS, make_agent
from brain.core.language import FUNC, make_language


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ach", type=float, default=0.15, help="答えるときのアセチルコリン（皮質の連想を 1−この値 倍）")
    ap.add_argument("--hippo", action="store_true", help="答えるときの思い出しに海馬も使う")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    eps = [e for e in C.load_episodes(C.ROOT / "data" / "experiences_plus.txt") if len(e) >= 4]
    allep = C.load_episodes(C.ROOT / "data" / "experiences_plus.txt")
    body = set(BODY_WORDS.values())
    out = {"seeds": []}
    for seed in (0, 1, 2):
        d = np.load(C.assoc_file(seed))
        ag = make_agent(list(d["concepts"]), d["w"], seed=seed, intent_mv=50)
        for k, v in json.loads(os.environ.get("KOKO_CFG", "{}")).items():
            setattr(ag.brain.cfg, k, v)
        ag.lang = make_language(extra_words=ag.brain.concepts, seed=seed)
        rng = np.random.default_rng(seed)
        qs = [eps[i] for i in rng.choice(len(eps), 40, replace=False)]
        rows = []
        ag.live(3000)
        for e in qs:
            cue, rest = e[:2], set(e[2:])
            both = {w for x in allep if cue[0] in x and cue[1] in x for w in x} - set(cue)
            # いまの返事
            n0 = len(ag.log)
            ag.hear(cue, from_person=True)
            rep = []
            for _ in range(30):
                ag.live(200)
                said = [s for s in ag.log[n0:] if s.aloud]
                if said:
                    rep = [w for w in said[0].words if w not in cue and w not in body and w not in FUNC]
                    break
            ans, sent = ag.answer(cue, ach=a.ach, hippo=a.hippo)
            ans = [w for w in ans if w not in body]
            rnd = list(rng.choice([c for c in ag.brain.concepts if c not in cue], 2, replace=False))
            f = lambda ws, S: float(np.mean([w in S for w in ws])) if ws else 0.0
            rows.append({"cue": cue, "episode": e, "reply": rep, "answer": ans, "sentence": sent,
                         "reply_same": f(rep, rest), "reply_mem": f(rep, both), "reply_empty": not rep,
                         "ans_same": f(ans, rest), "ans_mem": f(ans, both), "ans_empty": not ans,
                         "rnd_same": f(rnd, rest), "rnd_mem": f(rnd, both)})
        summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.startswith(("reply_", "ans_", "rnd_"))}
        out["seeds"].append({"seed": seed, "summary": summ, "rows": rows})
        print(f"個体 {seed}: その出来事の答え いまの返事 {summ['reply_same']:.0%}・H32 {summ['ans_same']:.0%}・でたらめ {summ['rnd_same']:.0%}、"
              f"記憶に合う答え いまの返事 {summ['reply_mem']:.0%}・H32 {summ['ans_mem']:.0%}・でたらめ {summ['rnd_mem']:.0%}、"
              f"返事なし {summ['reply_empty']:.0%}・答えなし {summ['ans_empty']:.0%}", flush=True)
        for r in rows[:6]:
            print(f"    「{' '.join(r['cue'])} は？」 いまの返事: {' '.join(r['reply']) or '（なし）'} / H32: {r['sentence'] or '（なし）'}"
                  f"   （出来事: {' '.join(r['episode'])}）", flush=True)
    (C.ROOT / "results" / f"e20_answer{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
