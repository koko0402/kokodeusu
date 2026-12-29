"""返事が話として噛み合うかを、出どころを隠して比べるための表を作る。

    python experiments/v4_blind.py            # 表 → results/v4_blind.tsv、答え → results/v4_blind_key.tsv
    python experiments/v4_blind.py --score    # 判定（results/v4_blind_rating.txt, 1行に0か1）を集計
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"


def make(n):
    from brain.core.flowbrain import FlowBrain
    from experiments.v3_stage1 import ctx, load_corpus
    from experiments.v4_mood import grow_mood
    from experiments.v4_train import split
    words, utts, dlg, test = load_corpus()
    P, _, T = split(utts, dlg, test)
    new = FlowBrain.load(R / "v3_stage1.npz", R / "v4_flow.npz", grow_mood(words, utts, dlg, test))
    new.remember(utts, P[:, 3])
    old, rng = new.b, np.random.default_rng(21)
    rows = T[rng.choice(len(T), n, replace=False)]
    wrong = T[rng.choice(len(T), n, replace=False)]
    table, key = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t出どころ\t作り方"]
    k = 0
    for i, r in enumerate(rows):
        h, m, b = ctx(utts, r)
        new.mood.m = 0.0
        for u in (b, m, h):
            if u is not None:
                new.mood.hear(u)
        s3, r3, _ = old.reply(h, m, b, rng=np.random.default_rng(i))
        s4, r4, _ = new.reply(h, m, b, rng=np.random.default_rng(i))
        opts = [("第3版", old.text(s3), r3), ("第4版", old.text(s4), r4), ("人", old.text(utts[r[3]]), "人"),
                ("でたらめ", old.text(utts[wrong[i][3]]), "人")]
        for j in rng.permutation(4):
            table.append(f"{k}\t{old.text(m) if m is not None else ''}\t{old.text(h)}\t{opts[j][1]}")
            key.append(f"{k}\t{opts[j][0]}\t{opts[j][2]}")
            k += 1
    (R / "v4_blind.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v4_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")


def score():
    key = [ln.split("\t") for ln in (R / "v4_blind_key.tsv").read_text(encoding="utf-8").split("\n")[1:]]
    val = [int(x) for x in (R / "v4_blind_rating.txt").read_text().split()]
    assert len(key) == len(val), (len(key), len(val))
    out = {s: {"噛み合った": sum(v for v, k in zip(val, key) if k[1] == s), "場面": sum(k[1] == s for k in key)}
           for s in ("でたらめ", "第3版", "第4版", "人")}
    out["第4版の作り方"] = {w: sum(k[1] == "第4版" and k[2] == w for k in key) for w in ("思い出し", "組み立て")}
    print(out)
    (R / "v4_blind.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    score() if a.score else make(a.n)
