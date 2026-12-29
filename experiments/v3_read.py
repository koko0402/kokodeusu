"""第3版：文学作品を読ませると、相手の話の中身をつかむ力が上がるか。

    python experiments/v3_literature.py   # 先に文学の教材を作る
    python experiments/v3_read.py         # 4条件を比べる → results/v3_read.json

どの条件も、1段目で育った同じ脳から始める。読み足す量は B〜D で同じ（38万場面ぶん）。
    A いまの脳（読み足さない）
    B 雑談をもう1周読む        … 「読む量が増えた」だけの効果を分けるため
    C 文学と雑談を半分ずつ読む
    D 文学だけ読む
測るもの：学習に使っていない雑談で、人の本当の返事を10個から選べる割合（1段目と同じ600場面）と、
読んでいない作品の中で、次の文を10個から選べる割合。
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "results" / "v3_stage1.npz"
LIT = ROOT / "results" / "v3_lit.npz"
OUT = ROOT / "results" / "v3_read.json"


def load_lit():
    z = np.load(LIT)
    h = np.split(z["h_flat"].astype(np.int64), np.cumsum(z["h_len"])[:-1])
    r = np.split(z["r_flat"].astype(np.int64), np.cumsum(z["r_len"])[:-1])
    src = z["src"]
    held = src >= np.quantile(src, 0.9)          # 最後の1割の作品は読ませずに試験に使う
    return h, r, z["kind"], held


def ten_choice_chat(brain, utts, T, n=600, seed=2):
    from experiments.v3_stage1 import ctx
    rng = np.random.default_rng(seed)
    rows = T[rng.choice(len(T), n, replace=False)]
    pool = T[:, 3]
    hit = 0
    for r in rows:
        others = rng.choice(pool[pool != r[3]], 9, replace=False)
        p = brain.expect(*ctx(utts, r))
        f = [brain.fit(p, utts[r[3]])] + [brain.fit(p, utts[o]) for o in others]
        hit += int(np.argmax(f) == 0)
    return hit / n


def ten_choice_lit(brain, h, r, idx, n=600, seed=4):
    rng = np.random.default_rng(seed)
    rows = rng.choice(idx, n, replace=False)
    hit = 0
    for i in rows:
        others = rng.choice(idx[idx != i], 9, replace=False)
        p = brain.expect(h[i])
        f = [brain.fit(p, r[i])] + [brain.fit(p, r[o]) for o in others]
        hit += int(np.argmax(f) == 0)
    return hit / n


def run(cond):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from brain.core.mimic import MimicBrain
    from experiments.v3_stage1 import ctx, load_corpus, pairs
    words, utts, dlg, test = load_corpus()
    P, T = pairs(utts, dlg, ~test), pairs(utts, dlg, test)
    h, r, kind, held = load_lit()
    lit_train, lit_test = np.where(~held)[0], np.where(held)[0]
    brain = MimicBrain.load(MODEL)
    rng = np.random.default_rng(10)
    N = len(P)
    plan = {"A": (0, 0), "B": (N, 0), "C": (N // 2, N - N // 2), "D": (0, N)}[cond]
    items = [("雑", int(k)) for k in rng.choice(len(P), plan[0], replace=plan[0] > len(P))]
    items += [("文", int(k)) for k in rng.choice(lit_train, plan[1], replace=plan[1] > len(lit_train))]
    items = [items[k] for k in rng.permutation(len(items))]
    voc, V = brain.voc, brain.voc.n
    for s in range(0, len(items), 512):
        hs, tg = [], np.zeros((len(items[s:s + 512]), V), np.float32)
        for b, (kd, k) in enumerate(items[s:s + 512]):
            if kd == "雑":
                c, reply = ctx(utts, P[k]), utts[P[k][3]]
            else:
                c, reply = (h[k], None, None), r[k]
            hs.append(brain.pred.code(*c))
            cw = voc.content(reply)
            if len(cw):
                tg[b, cw] = 1.0 / len(cw)
            else:
                tg[b, 3] = 1.0
        brain.pred.read.learn(hs, tg, 1.0)
        if (s // 512) % 150 == 0:
            print(f"  {cond} {s}/{len(items)}", flush=True)
    res = {"条件": cond, "雑談の10択": ten_choice_chat(brain, utts, T),
           "文学の10択": ten_choice_lit(brain, h, r, lit_test),
           "文学の会話文の10択": ten_choice_lit(brain, h, r, lit_test[kind[lit_test] == 1], n=300)}
    if cond == "C":
        np.savez(ROOT / "results" / "v3_read_C.npz", W=brain.pred.read.W.astype(np.float16), b=brain.pred.read.b)
    print(res, flush=True)
    return res


def main():
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(run, ["A", "B", "C", "D"]))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("保存:", OUT)


if __name__ == "__main__":
    main()
