"""覚えた出来事を、自分で文にして言い直せるか（実際の雑談で）。

    python experiments/v10_tell.py --n 40

v9_events_talk.py と同じ試験用の会話・同じ隠し方。文の2つの役（例「娘に」「自転車を」）を隠した手がかりだけを
聞かせ、出来事の記憶から役の語を読み出して（events.py の tell）、聞いた順のくせ（telling.py）で文に並べる。
  例：手がかり「昨日 、 買い まし た 。」→ 脳「昨日 、 娘 に 自転車 を 買い まし た 。」
見るもの
  - 隠した2つの役が、両方とも正しいつなぎの語つきで文に入ったか
  - 聞いた文とまったく同じ文を言えたか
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
from experiments.v9_events_talk import COND, N_FUNC, questions, sentences  # noqa: E402

R = ROOT / "results"
CONDS = {k: COND[k] for k in ("結びつきあり", "語順なし", "言葉の集まり")}


def has(seq, a, b):
    return any(seq[t] == a and seq[t + 1] == b for t in range(len(seq) - 1))


def keep(said, rel=0.25, absmin=6):
    if not said:
        return said
    top = max(s for _, s in said.values())
    return {f: (w, s) for f, (w, s) in said.items() if s >= max(absmin, rel * top)}


def run_dialogue(args):
    from brain.core.events import EventMemory
    from brain.core.telling import FuncOrder
    from brain.core.replay import SeqReplay
    sents, func_all, seed = args
    func = sorted({w for s in sents for w in s if w in func_all})
    content = sorted({w for s in sents for w in s if w not in func_all})
    if len(func) < 2 or len(content) < 4:
        return []
    qs = []
    for k, s in enumerate(sents):
        pos = questions(s, func_all)
        pairs = [(i, j) for i in pos for j in pos if i < j and s[i] != s[j] and s[i + 1] != s[j + 1]
                 and s[i] not in s[j + 2:] and s[j] not in s[:i]]
        if pairs:
            qs.append((k, *pairs[int(np.random.default_rng(seed + k).integers(len(pairs)))]))
    if not qs:
        return []
    order = FuncOrder(func)
    for s in sents:
        order.learn(s, s)
    out = []
    vocab = sorted({w for s in sents for w in s})
    for name, kw in CONDS.items():
        m = EventMemory(content, func, seed=seed, **kw)
        rp = SeqReplay(vocab, m.ne, seed=seed)
        evs = []
        for s in sents:
            m.listen(s)
            rp.learn(s, m.last)
            evs.append(m.last)
        for k, i, j in qs:
            s = sents[k]
            cue = [w for q, w in enumerate(s) if q not in (i, i + 1, j, j + 1)]
            ed, _ = m.recall(cue)
            tries = {"語順の記憶で言い直す": rp.say(np.nonzero(ed > 0)[0])}
            if name == "結びつきあり":
                tries["役を読み出して並べる（前の案）"] = order.compose(keep(m.tell(cue, sorted({w for w in s if w in m.func}))))
                tries["正しい出来事を渡したとき（言い直しだけの力）"] = rp.say(evs[k])
            for how, got in tries.items():
                out.append({"cond": f"{name}／{how}", "both": has(got, s[i], s[i + 1]) and has(got, s[j], s[j + 1]),
                            "one": has(got, s[i], s[i + 1]) or has(got, s[j], s[j + 1]), "exact": got == s,
                            "cue": " ".join(cue), "heard": " ".join(s), "said": " ".join(got)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max_sent", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v10_tell.json")
    a = ap.parse_args()
    from experiments.v3_stage1 import load_corpus
    words, utts, dlg, test = load_corpus()
    func_all = set(words[:N_FUNC])
    jobs = []
    for d in np.where(test)[0][: a.n]:
        idx = np.where(dlg == d)[0]
        sents = [s for i in idx for s in sentences(words, utts[i]) if len(s) >= 3][: a.max_sent]
        jobs.append((sents, func_all, int(d)))
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [r for rs in ex.map(run_dialogue, jobs) for r in rs]
    print(f"{time.time() - t:.0f}秒", flush=True)
    conds = list(dict.fromkeys(r["cond"] for r in res))
    summ = {c: {"文": sum(r["cond"] == c for r in res),
                "隠した2つの役が両方正しく入った": float(np.mean([r["both"] for r in res if r["cond"] == c])),
                "1つは入った": float(np.mean([r["one"] for r in res if r["cond"] == c])),
                "聞いた文とまったく同じ": float(np.mean([r["exact"] for r in res if r["cond"] == c]))} for c in conds}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    for r in [r for r in res if r["cond"] == "結びつきあり／語順の記憶で言い直す"][:20]:
        print("聞いた:", r["heard"], "\n手がかり:", r["cue"], "\n言った:", r["said"], "○" if r["both"] else "×", "\n")
    (R / a.out).write_text(json.dumps({"まとめ": summ, "例": res[:90]}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
