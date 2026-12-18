"""P2 の検証：今日の出来事を1回で覚え、眠ると皮質に定着するか（R3・R4、仮説 H5）。

手順（個体ごと）
  1. いつもの経験（experiences.txt）を3周聞かせる＝これまでの人生
  2. 今日の出来事（today.txt）を1回ずつ聞かせる。海馬も皮質も同時に覚える
  3. すぐに思い出しテスト（海馬あり）
  4. 2つに分ける
       睡眠あり：眠って海馬に再生させる
       睡眠なし：同じ時間、起きて考えごとをする（学習はしない）
  5. 海馬の記憶を消して（日がたって薄れた状態）、皮質だけで思い出しテスト
     昔の出来事も同じようにテストして、睡眠で古い記憶が壊れていないかも見る

思い出しテスト：出来事の最初の概念だけを外から押し、皮質でよく発火した概念の
上位が、その出来事の残りの概念と何個一致するか。

    python experiments/p2_sleep.py --quick
    python experiments/p2_sleep.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from brain.core.hippocampus import MemoryBrain  # noqa: E402
from brain.core.thinker import ThinkerConfig  # noqa: E402
import r1_spontaneous as R  # noqa: E402


CORTEX_SLOW = 0.1
# 思い出すときは「注意して起きている」状態にする（アセチルコリン 0.7）。
# 0 のままだと、昔の強い連想が新しい記憶を押しのけて、覚えた直後でも17%しか思い出せなかった。
RECALL_ACH = 0.7


def recall_score(b: MemoryBrain, episodes: list[list[str]]) -> float:
    scores = []
    for ep in episodes:
        act = b.recall(ep[0], ach=RECALL_ACH)
        act[b.index[ep[0]]] = -1
        partners = {b.index[w] for w in ep[1:]}
        top = set(np.argsort(-act)[: len(partners)].tolist())
        scores.append(len(top & partners) / len(partners))
    return float(np.mean(scores))


def recall_score2(b: MemoryBrain, episodes: list[list[str]]) -> float:
    """最初の2語を手がかりにして、残りの語を思い出せた割合（4語以上の出来事だけ）。"""
    scores = []
    for ep in episodes:
        if len(ep) < 4:
            continue
        act = b.recall(ep[:2], ach=RECALL_ACH)
        for w in ep[:2]:
            act[b.index[w]] = -1
        partners = {b.index[w] for w in ep[2:]}
        top = set(np.argsort(-act)[: len(partners)].tolist())
        scores.append(len(top & partners) / len(partners))
    return float(np.mean(scores)) if scores else float("nan")


def run_seed(seed: int, sleep_ms: int, base_epochs: int) -> dict:
    base = R.load_episodes(ROOT / "data" / "experiences.txt")
    today = R.load_episodes(ROOT / "data" / "today.txt")
    concepts = sorted({w for e in base + today for w in e})
    b = MemoryBrain(concepts, ThinkerConfig(seed=seed))
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    b.hippo = False                      # これまでの人生は、すでに皮質に定着している扱い
    for _ in range(base_epochs):
        for i in rng.permutation(len(base)):
            b.experience(base[i])
    b.hippo = True
    # 皮質は学習が遅い（仮説 H5 の前提）。これまでの人生は何度も繰り返された経験を
    # 3周に縮めて聞かせたので、1回きりの今日の出来事は学習率を1/10にして扱う。
    b.assoc.lr = b.cfg.lr * CORTEX_SLOW
    for ep in today:                     # 今日の出来事は1回ずつ
        b.experience(ep)
    t_learn = time.perf_counter() - t0
    old_test = [base[i] for i in rng.choice(len(base), 12, replace=False)]

    res = {"seed": seed, "learn_s": t_learn,
           "chance": float(np.mean([(len(e) - 1) / (b.m - 1) for e in today])),
           "直後（海馬あり）": recall_score(b, today),
           "昔の出来事・直後": recall_score(b, old_test)}

    for name in ("睡眠あり", "睡眠なし", "交互睡眠"):
        x = copy.deepcopy(b)
        t1 = time.perf_counter()
        if name == "交互睡眠":
            x.sleep(sleep_ms, interleave=True)
        elif name == "睡眠あり":
            replayed = x.sleep(sleep_ms)
            today_ids = sorted({x.index[w] for e in today for w in e})
            res["再生のうち今日の概念の割合"] = float(replayed[today_ids].sum() / max(replayed.sum(), 1))
        else:
            x.run(sleep_ms)
        x.forget_hippocampus()
        res[f"{name}・翌日（海馬なし）"] = recall_score(x, today)
        res[f"昔の出来事・{name}"] = recall_score(x, old_test)
        res[f"{name}_s"] = time.perf_counter() - t1
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sleep-s", type=float, default=60.0)
    a = ap.parse_args()
    seeds = a.seeds[:1] if a.quick else a.seeds
    sleep_ms = int((10 if a.quick else a.sleep_s) * 1000)
    rows = []
    for s in seeds:
        r = run_seed(s, sleep_ms, base_epochs=1 if a.quick else 3)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))
    tag = "quick" if a.quick else "seed" + "_".join(map(str, seeds))
    out = ROOT / "results" / f"p2_sleep_{tag}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
