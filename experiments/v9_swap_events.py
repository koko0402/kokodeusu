"""役を入れ替えた文を「聞いたことがない」と見分けられるか（出来事の記憶の主語入れ替え試験）。

    python experiments/v9_swap_events.py --n 60

試験用の会話を1本ずつ出来事の記憶に聞かせたあと、聞いた文と、その文の「〇〇に」「〇〇を」の
〇〇どうしを入れ替えた文（例：「娘に自転車を買った」→「自転車に娘を買った」）を聞かせ、
出来事の細胞がどれだけ強く呼び出されるか（聞いたことがある感じ）を比べる。
語の集まりは同じなので、言葉の集まりとして覚える脳には区別できない（半々）。
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v9_events_talk import COND, N_FUNC, questions, sentences  # noqa: E402

R = ROOT / "results"


def run(args):
    from brain.core.events import EventMemory
    sents, func_all, seed = args
    func = sorted({w for s in sents for w in s if w in func_all})
    content = sorted({w for s in sents for w in s if w not in func_all})
    pairs = []
    for s in sents:
        pos = questions(s, func_all)
        c = [(i, j) for i in pos for j in pos if i < j and s[i] != s[j] and s[i + 1] != s[j + 1]]
        if c:
            i, j = c[0]
            v = list(s)
            v[i], v[j] = s[j], s[i]
            pairs.append((s, v))
    if not pairs or len(func) < 2:
        return []
    out = []
    for name, kw in COND.items():
        m = EventMemory(content, func, seed=seed, **kw)
        for s in sents:
            m.listen(s)
        for s, v in pairs:
            a, b = m.familiar(s), m.familiar(v)
            out.append({"cond": name, "win": a > b, "tie": abs(a - b) < 1e-9, "orig": " ".join(s), "swap": " ".join(v),
                        "f_orig": a, "f_swap": b})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    from experiments.v3_stage1 import load_corpus
    words, utts, dlg, test = load_corpus()
    func_all = set(words[:N_FUNC])
    jobs = []
    for d in np.where(test)[0][: a.n]:
        idx = np.where(dlg == d)[0]
        sents = [s for i in idx for s in sentences(words, utts[i]) if len(s) >= 3][:40]
        jobs.append((sents, func_all, int(d)))
    with ProcessPoolExecutor(4) as ex:
        res = [r for rs in ex.map(run, jobs) for r in rs]
    summ = {}
    for c in COND:
        rs = [r for r in res if r["cond"] == c]
        summ[c] = {"文": len(rs), "聞いた文のほうを強く感じた": float(np.mean([r["win"] for r in rs])),
                   "差なし": float(np.mean([r["tie"] for r in rs]))}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    (R / "v9_swap_events.json").write_text(json.dumps({"まとめ": summ, "例": res[:40]}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
