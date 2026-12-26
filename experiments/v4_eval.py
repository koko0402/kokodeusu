"""第4版の測定：相手の話の中身をつかむ力が、作りを変えて上がったか。

    python experiments/v4_eval.py --base <第3版のモデル>    # → results/v4_eval.json

試験1  10択（第3版と同じ試験・同じ600場面、と、場面を増やした4000場面）
       人の本当の返事と、ほかの会話から取った9つを並べて、本当の返事を選べるか。でたらめなら10%。
試験2  同じ人の10択
       9つのはずれを、同じ会話で同じ人が言った別の発言にする。口ぐせや話し方、会話全体の話題では
       見分けられないので、「直前の話の中身」をつかんでいないと当たらない。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.flow import FlowField  # noqa: E402
from experiments.v3_stage1 import ctx, load_corpus  # noqa: E402
from experiments.v4_train import CONDS, grow_cells, split, train  # noqa: E402


def scenes(T, n, seed=2):
    """ほかの会話から9つ。第3版の ten_choice と同じ乱数の使い方（seed=2, n=600 で同じ問題になる）。"""
    rng = np.random.default_rng(seed)
    rows = T[rng.choice(len(T), min(n, len(T)), replace=False)]
    pool = T[:, 3]
    C = np.array([[r[3], *rng.choice(pool[pool != r[3]], 9, replace=False)] for r in rows])
    return rows, C


def scenes_same(T, dlg, n, seed=2):
    """同じ会話・同じ人の別の発言から9つ（発言は交互なので、番号の偶奇が人を表す）。"""
    rng = np.random.default_rng(seed)
    said = defaultdict(list)
    for r in T:
        said[(dlg[r[3]], r[3] % 2)].append(r[3])
    ok = np.array([r for r in T if len(said[(dlg[r[3]], r[3] % 2)]) >= 10])
    rows = ok[rng.choice(len(ok), min(n, len(ok)), replace=False)]
    C = np.array([[r[3], *rng.choice([x for x in said[(dlg[r[3]], r[3] % 2)] if x != r[3]], 9, replace=False)]
                  for r in rows])
    return rows, C


def hits_flow(field, fired, rows, C):
    h = field.context(fired, rows)[0]
    y = field.reply(fired, C.ravel())[0].view(len(rows), C.shape[1], -1)
    return ((y @ h[:, :, None])[:, :, 0].argmax(1) == 0).numpy()


def hits_v3(brain, utts, rows, C):
    out = []
    for r, c in zip(rows, C):
        p = brain.expect(*ctx(utts, r))
        out.append(int(np.argmax([brain.fit(p, utts[x]) for x in c])) == 0)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "results" / "v3_stage1.npz"))
    ap.add_argument("--conds", default="full,order,shuffle,words")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "v4_eval.json"))
    a = ap.parse_args()
    words, utts, dlg, test = load_corpus()
    P, _, T = split(utts, dlg, test)
    tests = {"600場面（第3版と同じ問題）": scenes(T, 600), "4000場面": scenes(T, 4000),
             "同じ人の別の発言": scenes_same(T, dlg, 4000)}
    res = {"場面数": {k: len(v[0]) for k, v in tests.items()}, "成績": {}}

    def put(name, hit):
        res["成績"].setdefault(name, []).append({k: float(h.mean()) for k, h in hit.items()})
        print(name, {k: round(float(h.mean()), 3) for k, h in hit.items()}, flush=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    if a.base != "none":
        from brain.core.mimic import MimicBrain
        base = MimicBrain.load(a.base)
        put("第3版", {k: hits_v3(base, utts, *v) for k, v in tests.items()})
        del base
    for cond in a.conds.split(","):
        cells, fired = grow_cells(utts, dlg, test, cond, len(words))
        for seed in range(a.seeds):
            field = FlowField(cells.n, seed=seed)
            train(field, fired, P, dlg, seed=seed, log=lambda *_: None)
            put(cond, {k: hits_flow(field, fired, *v) for k, v in tests.items()})
            if cond == "full" and seed == 0:
                np.savez(ROOT / "results" / "v4_flow.npz", cond=cond, seed=seed, **cells.state(), **field.state())


if __name__ == "__main__":
    main()
