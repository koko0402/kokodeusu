"""出来事の記憶の実演：試験用の会話を1本聞かせて、あとで役を聞く → results/v9_demo.txt

    python experiments/v9_demo.py --k 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v9_events_talk import N_FUNC, questions, sentences  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1, help="試験用の会話の何本目か")
    a = ap.parse_args()
    from brain.core.events import EventMemory
    from experiments.v3_stage1 import load_corpus
    words, utts, dlg, test = load_corpus()
    func_all = set(words[:N_FUNC])
    d = int(np.where(test)[0][a.k])
    idx = np.where(dlg == d)[0]
    sents = [s for i in idx for s in sentences(words, utts[i]) if len(s) >= 3][:40]
    func = sorted({w for s in sents for w in s if w in func_all})
    content = sorted({w for s in sents for w in s if w not in func_all})
    mems = {"結びつきあり": EventMemory(content, func, seed=d), "言葉の集まり": EventMemory(content, func, seed=d, binding=False)}
    for m in mems.values():
        for s in sents:
            m.listen(s)
    lines = [f"試験用の会話 {a.k + 1} 本目（{len(sents)}文）を1回ずつ聞かせたあとに聞く。", ""]
    for k, s in enumerate(sents):
        pos = questions(s, func_all)
        pairs = [(i, j) for i in pos for j in pos if i < j and s[i] != s[j] and s[i + 1] != s[j + 1]
                 and s[i] not in s[j + 2:] and s[j] not in s[:i]]
        if not pairs:
            continue
        i, j = pairs[int(np.random.default_rng(d + k).integers(len(pairs)))]
        cue = [w for q, w in enumerate(s) if q not in (i, i + 1, j, j + 1)]
        lines.append("聞いた文：" + "".join(s))
        for t in (i, j):
            p = s[t + 1]
            shown = "".join("（　）" + p if q == t else ("（　）" + s[q + 1] if q in (i, j) else w)
                            for q, w in enumerate(s) if q not in (i + 1, j + 1))
            got = {n: m.ask(cue, p)[0] for n, m in mems.items()}
            lines.append(f"  「{p}」の（　）は？  {shown}")
            lines.append(f"    正解 {s[t]}｜結びつきあり {got['結びつきあり']}｜言葉の集まり {got['言葉の集まり']}")
        lines.append("")
    out = ROOT / "results" / "v9_demo.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
