"""会話野 第1版の測定（記録用。結果は results/talk_fluent_v1.json）。第2版は talk_v2.py。

第1版は data/talk/nichijou.txt だけで育てた。その後この教材は第2版で少し変えたので、いま動かすと数字は少しずれる。
日常会話の手本で育て（教師あり）、初めて聞く言い方にどれだけ返せるかを測る。

  python experiments/talk_fluent.py                 # 4条件×2個体（並べて計算）
  python experiments/talk_fluent.py --only 全部あり --seeds 1

条件
  全部あり             混ぜる層あり、直前の自分の言葉あり
  混ぜる層なし         入力から口へ直接つなぐ（組み合わせに反応する細胞がない）
  直前の言葉なし       前のターンに自分が何を言ったかを使わない
  聞かない（口まね）   相手のひと言を聞かずに話す。手本の言い回しだけを覚えた状態

測るもの（各場面の最後の言い方は学習に使わず残してある＝初めて聞く言い方）
  手本どおり   返事が先生の手本と1語も違わない割合
  噛み合い     返事にいちばん近い手本の返事（言葉の並びの近さで選ぶ）が、その場面の手本である割合
  崩れなし     返事の中の隣り合う2語が、すべて手本のどこかに出てくる並びで、ちゃんと言い終わる割合
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from brain.core.talk import END, Lexicon, TalkArea, detok, load_scenes  # noqa: E402

CORPUS = os.path.join(ROOT, "data/talk/nichijou.txt")
CONDS = {
    "全部あり": dict(),
    "混ぜる層なし": dict(mixing=False),
    "直前の言葉なし": dict(use_ctx=False),
    "聞かない（口まね）": dict(use_heard=False),
}


def build(hold_out: bool = True):
    scenes = load_scenes(CORPUS, hold_out=hold_out)
    words = [w for s in scenes for x in s.inputs + s.test + [s.reply, s.ctx] for w in x]
    return scenes, Lexicon(words)


def train(ta: TalkArea, scenes, epochs: int, seed: int, log=None) -> None:
    """昼：手本と一緒に言う。夜：その日の手本をでたらめな順に思い返す（ここでは1周＝1日）。"""
    data = [(i, s.ctx, s.reply) for s in scenes for i in s.inputs]
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        idx = rng.permutation(len(data))
        lr = 0.5 if ep < epochs * 2 // 3 else 0.2               # 後半は学習率を下げる
        acc = [ta.teach([data[j] for j in idx[k:k + 32]], lr=lr) for k in range(0, len(idx), 32)]
        if log:
            log(ep, float(np.mean(acc)))


def edit(a: list[str], b: list[str]) -> int:
    d = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return int(d[-1])


def score(ta: TalkArea, scenes, which: str = "test") -> dict:
    items = [(s, s.test[0] if which == "test" else s.inputs[0]) for s in scenes if (s.test or which != "test")]
    outs = ta.reply([x for _, x in items], [s.ctx for s, _ in items])
    replies = [s.reply for s in scenes]
    bigrams = set()
    for r in replies:
        seq = ["<始>"] + r + [END]
        bigrams.update(zip(seq, seq[1:]))
    exact = intent = clean = 0
    ex = []
    for (s, x), o in zip(items, outs):
        exact += o == s.reply
        near = min(range(len(scenes)), key=lambda k: edit(o, replies[k]))
        intent += replies[near] == s.reply
        seq = ["<始>"] + o + [END]
        ok = len(o) < 24 and all(bg in bigrams for bg in zip(seq, seq[1:]))
        clean += ok
        ex.append(dict(scene=s.name, ctx=detok(s.ctx), said=detok(x), reply=detok(o), gold=detok(s.reply),
                       exact=o == s.reply, intent=replies[near] == s.reply, clean=bool(ok)))
    n = len(items)
    return dict(exact=exact / n, intent=intent / n, clean=clean / n, n=n, examples=ex)


def run_one(args) -> dict:
    cond, seed, epochs, n_h = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    scenes, lex = build()
    ta = TalkArea(lex, seed=seed, n_h=n_h, **CONDS[cond])
    t0 = time.time()
    curve = []

    def log(ep, acc):
        curve.append(acc)
        print(f"  [{cond} 個体{seed}] {ep + 1}日目 練習で手本どおりの語 {acc:.3f} ({time.time() - t0:.0f}秒)", flush=True)

    train(ta, scenes, epochs, seed, log)
    te = score(ta, scenes, "test")
    tr = score(ta, scenes, "train")
    if cond == "全部あり" and seed == 0:
        np.savez_compressed(os.path.join(ROOT, "results/talk_model.npz"), w_out=ta.w_out, b_out=ta.b_out,
                            h_mean=ta.h_mean, seed=seed, n_h=n_h)
    return dict(cond=cond, seed=seed, curve=curve, test=te, train={k: v for k, v in tr.items() if k != "examples"},
                minutes=(time.time() - t0) / 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n_h", type=int, default=4000)
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/talk_fluent_v1.json")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    conds = [a.only] if a.only else list(CONDS)
    jobs = [(c, s, a.epochs, a.n_h) for s in range(a.seeds) for c in conds]
    scenes, lex = build()
    print(f"場面 {len(scenes)}、言葉 {len(lex)} 語、練習の言い方 {sum(len(s.inputs) for s in scenes)}、"
          f"初めて聞く言い方（試験） {sum(len(s.test) for s in scenes)}")
    with Pool(min(a.procs, len(jobs))) as p:
        res = p.map(run_one, jobs)
    for c in conds:
        rs = [r for r in res if r["cond"] == c]
        f = lambda k: np.mean([r["test"][k] for r in rs])  # noqa: E731
        print(f"{c:　<9} 初めての言い方: 手本どおり {f('exact'):.2f}  噛み合い {f('intent'):.2f}  崩れなし {f('clean'):.2f}"
              f"   ／ 練習した言い方: 手本どおり {np.mean([r['train']['exact'] for r in rs]):.2f}")
    json.dump(res, open(os.path.join(ROOT, a.out), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
