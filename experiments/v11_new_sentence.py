"""聞いたことのない文を言えるか：頭の中の順番と、口に出す語を分ける（実際の雑談で）。

    python experiments/v11_new_sentence.py --n 40

試験用の会話を1本ずつ、出来事の記憶（events.py）と語順の記憶（replay.py）に1回だけ聞かせる。そのあと、
聞いた文をもとに、聞いたことのない文を2種類言わせる。
  入れ替え：「娘 に 自転 車 を 買い まし た」の「娘」を、同じ会話で「に」の前に出てきた別の語（例「友達」）にして
            「友達 に 自転 車 を …」と言う
  短くする：役を1つ（「自転 車 を」）抜いて「昨日 、 娘 に 買い まし た 。」と言う
言わせ方
  - 分ける：頭の中では覚えた文を順にたどり、口に出すところで語を入れ替える・飛ばす（replay.say の inner=True）
  - 分けない：入れ替えた語・飛ばした語のところで、頭の中の語も変える（比べ役）
  - 参考：何も変えずに言い直したとき、聞いた文とまったく同じになった割合（この回路の言い直しの上限）
どの出来事を言うかは、その文を聞いたときに割り当てた出来事の細胞を渡す（言う力だけを見るため）。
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
from experiments.v9_events_talk import N_FUNC, questions, sentences  # noqa: E402

R = ROOT / "results"


def run_dialogue(args):
    from brain.core.events import EventMemory
    from brain.core.replay import SeqReplay
    sents, func_all, seed = args
    func = sorted({w for s in sents for w in s if w in func_all})
    content = sorted({w for s in sents for w in s if w not in func_all})
    if len(func) < 2 or len(content) < 4:
        return []
    m = EventMemory(content, func, seed=seed)
    rp = SeqReplay(sorted({w for s in sents for w in s}), m.ne, seed=seed, func=func)
    evs = []
    for s in sents:
        m.listen(s)
        rp.learn(s, m.last)
        evs.append(m.last)
    before = {}                       # つなぎの語 → その前に出てきた中身の語
    for s in sents:
        for t in questions(s, func_all):
            before.setdefault(s[t + 1], set()).add(s[t])
    rng = np.random.default_rng(seed)
    heard = {tuple(s) for s in sents}
    out = []
    for k, s in enumerate(sents):
        pos = [t for t in questions(s, func_all) if s.count(s[t]) == 1]
        if not pos:
            continue
        out.append({"how": "参考：そのまま言い直す", "ok": rp.say(evs[k]) == s})
        t = pos[int(rng.integers(len(pos)))]
        cand = sorted(before.get(s[t + 1], set()) - set(s))
        if cand:
            new = cand[int(rng.integers(len(cand)))]
            target = s[:t] + [new] + s[t + 1:]
            for name, inner in (("入れ替え／分ける", True), ("入れ替え／分けない", False)):
                got = rp.say(evs[k], swap={s[t]: new}, inner=inner)
                out.append({"how": name, "ok": got == target, "new": tuple(target) not in heard,
                            "heard": " ".join(s), "target": " ".join(target), "said": " ".join(got)})
        if len(pos) >= 2 or len(s) > 6:
            target = s[:t] + s[t + 2:]
            for name, inner in (("短くする／分ける", True), ("短くする／分けない", False)):
                got = rp.say(evs[k], skip={s[t]}, inner=inner)
                out.append({"how": name, "ok": got == target, "new": tuple(target) not in heard,
                            "heard": " ".join(s), "target": " ".join(target), "said": " ".join(got)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max_sent", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v11_new_sentence.json")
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
    hows = list(dict.fromkeys(r["how"] for r in res))
    summ = {h: {"文": sum(r["how"] == h for r in res), "狙った文をそのまま言えた": float(np.mean([r["ok"] for r in res if r["how"] == h])),
                "狙った文が聞いたことのない文だった": float(np.mean([r.get("new", False) for r in res if r["how"] == h]))} for h in hows}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    for r in [r for r in res if r["how"].endswith("分ける")][:16]:
        print(r["how"], "\n 聞いた:", r["heard"], "\n 狙い:", r["target"], "\n 言った:", r["said"], "○" if r["ok"] else "×")
    (R / a.out).write_text(json.dumps({"まとめ": summ, "例": [r for r in res if "heard" in r][:120]}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
