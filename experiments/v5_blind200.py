"""噛み合いの判定を新しい200場面で確かめ直す（第4版の組み立て 対 第5版の組み立て）。

    python experiments/v5_blind200.py      # → results/v5_blind200.tsv と答え（約30分）

v5_compose.py の50場面とは別の、試験の会話200場面を使う。1場面に3つの返事
（第4版の組み立て・第5版の組み立て・でたらめ＝別の会話の人の返事）を混ぜて並べ、出どころを隠す。
判定は results/v5_blind200_rating.txt に1行1つ（1＝噛み合う、0＝噛み合わない）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v4_compose import R, run, setup  # noqa: E402


def main(n=200, beta=5.0):
    from brain.core.longspeak import SeqSpeaker
    from experiments.v3_stage1 import ctx
    fb, utts, Va, T, seen, V = setup()
    rows = T[np.random.default_rng(31).choice(len(T), n, replace=False)]
    res = run(fb, utts, rows, seen, V, {"第4版": ("gen", beta)})
    fb.b.speak = SeqSpeaker.load(fb.b.speak, fb.cells, R / "v5_speak.npz")
    res.update(run(fb, utts, rows, seen, V, {"第5版": ("gen", beta)}))
    rng = np.random.default_rng(32)
    wrong = T[rng.choice(len(T), n, replace=False)]
    table, key, k = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t場面\t出どころ"], 0
    for i, r in enumerate(rows):
        h, m, _ = ctx(utts, r)
        opts = [("第4版", res["第4版"]["返事"][i]), ("第5版", res["第5版"]["返事"][i]),
                ("でたらめ", fb.b.text(utts[wrong[i][3]]))]
        for j in rng.permutation(3):
            table.append(f"{k}\t{fb.b.text(m) if m is not None else ''}\t{fb.b.text(h)}\t{opts[j][1]}")
            key.append(f"{k}\t{i}\t{opts[j][0]}")
            k += 1
    (R / "v5_blind200.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v5_blind200_key.tsv").write_text("\n".join(key), encoding="utf-8")


if __name__ == "__main__":
    main()
