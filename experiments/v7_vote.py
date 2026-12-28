"""意味の場をいくつか別々に育て、返事の候補に「みんなで点を入れる」と10択が上がるかを見る。

    python experiments/v7_vote.py --use "" --n 4          # 元の教材だけで4つ
    python experiments/v7_vote.py --use jmrd,jdd --n 4    # 足した教材で4つ

大脳皮質の同じ働きをする小さなまとまり（コラム）がたくさん並んで、それぞれの答えを
足し合わせるのに近い。ひとつひとつは同じ作り・同じ教材で、最初のつながりと
教材を聞く順番だけが違う。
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


def vote_ten(fields, fired, rows, dlg, seed=1):
    """v6_field.hard_ten と同じ候補（同じ会話のほかの発言9つ）で、場ごとの合い方を足して選ぶ。"""
    rng = np.random.default_rng(seed)
    hs = [f.context(fired, rows)[0] for f in fields]
    hit = {k: [] for k in range(1, len(fields) + 1)}
    for i, r in enumerate(rows):
        same = np.where(dlg == dlg[r[3]])[0]
        same = same[(same != r[3]) & (same != r[0])]
        ids = np.concatenate([[r[3]], rng.choice(same, 9, replace=len(same) < 9)])
        s = 0
        for k, (f, h) in enumerate(zip(fields, hs), 1):
            s = s + f.reply(fired, ids)[0] @ h[i]
            hit[k].append(int(s.argmax()) == 0)
    return {k: float(np.mean(v)) for k, v in hit.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    from brain.core.flow import FlowField
    from experiments.v4_train import train
    from experiments.v7_more_data import build
    utts, dlg2, P, P2, va, te, cells, fired, info, z = build(a.use)
    fields = []
    for s in range(a.n):
        f = FlowField(cells.n, d=256, seed=s)
        train(f, fired, P2, dlg2, seed=s)
        fields.append(f)
    res = {"教材": info, "調整用": vote_ten(fields, fired, va, dlg2), "試験": vote_ten(fields, fired, te, dlg2)}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    tag = a.use.replace(",", "_") or "base"
    (R / f"v7_vote_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
