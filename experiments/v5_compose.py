"""語順の細胞を出口につないだ話す野（第5版）で組み立てた文を、第4版と比べる。

    python experiments/v5_compose.py          # → results/v5_compose.json と目隠しの表

v4_compose.py と同じ120場面・同じ乱数で、話す野だけを差しかえる。
目隠しの表は、第4版の組み立て・第5版の組み立て・人の返事・でたらめ（別の会話の人の返事）を混ぜたもの。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v4_compose import R, run, setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    from brain.core.longspeak import SeqSpeaker
    from experiments.v3_stage1 import ctx
    fb, utts, Va, T, seen, V = setup()
    old = fb.b.speak
    new = SeqSpeaker.load(old, fb.cells, R / "v5_speak.npz")
    if a.tune:
        rows = Va[np.random.default_rng(3).choice(len(Va), 60, replace=False)]
        fb.b.speak = new
        run(fb, utts, rows, seen, V, {f"後押し {b}": ("gen", b) for b in (0.0, 3.0, 5.0, 8.0)})
        return
    rows = T[np.random.default_rng(21).choice(len(T), a.n, replace=False)]
    res = run(fb, utts, rows, seen, V, {"第4版・後押しあり": ("gen", a.beta)})
    fb.b.speak = new
    res.update({k: v for k, v in run(fb, utts, rows, seen, V, {
        "第5版・後押しなし": ("gen", 0.0), "第5版・後押しあり": ("gen", a.beta),
        "ふつうの返事（第5版）": ("mix", a.beta)}).items() if k != "人の本当の返事"})
    res["相手の発言"] = [fb.b.text(utts[r[0]]) for r in rows]
    res["人の返事"] = [fb.b.text(utts[r[3]]) for r in rows]
    (R / "v5_compose.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    rng = np.random.default_rng(6)
    wrong = T[rng.choice(len(T), len(rows), replace=False)]
    table, key, k = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t出どころ"], 0
    for i, r in enumerate(rows[:50]):
        h, m, _ = ctx(utts, r)
        opts = [("第4版", res["第4版・後押しあり"]["返事"][i]), ("第5版", res["第5版・後押しあり"]["返事"][i]),
                ("人", fb.b.text(utts[r[3]])), ("でたらめ", fb.b.text(utts[wrong[i][3]]))]
        for j in rng.permutation(4):
            table.append(f"{k}\t{fb.b.text(m) if m is not None else ''}\t{fb.b.text(h)}\t{opts[j][1]}")
            key.append(f"{k}\t{opts[j][0]}")
            k += 1
    (R / "v5_compose_blind.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v5_compose_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")


if __name__ == "__main__":
    main()
