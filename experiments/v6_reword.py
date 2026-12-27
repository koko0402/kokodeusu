"""思い出した人の文を、相手の言葉に合わせて言い換える（brain/core/reword.py）を試す。

    python experiments/v6_reword.py           # 調整用の会話80場面 → results/v6_reword.txt（約5分）

語の仲間の感じ（前後に来る語の似かた）のしきい値 near を変えて、言い換えが起きた割合と実際の文を並べる。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v4_compose import R, setup  # noqa: E402


def main(nears=(0.0, 0.6, 0.75)):
    from brain.core.longspeak import SeqSpeaker
    from brain.core.reword import kin_sense, reword
    from experiments.v3_stage1 import ctx, load_corpus
    fb, utts, Va, T, seen, V = setup()
    _, _, dlg, test = load_corpus()
    kin = kin_sense(utts, V, ~test[dlg])
    fb.b.speak = SeqSpeaker.load(fb.b.speak, fb.cells, R / "v5_speak.npz")
    rows = Va[np.random.default_rng(3).choice(len(Va), 80, replace=False)]
    base = []
    for i, r in enumerate(rows):
        c = ctx(utts, r)
        fb.mood.m = 0.0
        base.append((c, fb.reply(*c, rng=np.random.default_rng(i), only="思い出し")[0]))
    lines = []
    for near in nears:
        n = 0
        lines.append(f"## 仲間の感じのしきい値 {near}")
        for c, s in base:
            t, k = reword(fb.b, s, c[0], kin, near=near)
            if k:
                n += 1
                lines += [f"相手> {fb.b.text(c[0])}", f"  元> {fb.b.text(s)}", f"  換> {fb.b.text(t)}"]
        lines.append(f"言い換えた割合 {n / len(base):.2f}\n")
        print(near, n / len(base), flush=True)
    (R / "v6_reword.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
