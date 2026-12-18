"""案7の検証：自己モデルの最小版は「自分が今何を考えているか」を当てられるか（仮説 H6, R10）。

手順
  1. いつもの経験で連想を学習（P1 と同じ）
  2. 独り言を言わせながら train 分動かす。口に出したことばが耳に入るたびに、
     見張り B のパターンと自己申告 S を結びつける
  3. 独り言なし・手がかりなしで test 分動かし、20ms ごとに
     「S が答えた概念」が「そのとき舞台で実際に燃えていた概念」に入っているかを数える

条件
  完全版          舞台を見張り、自分の声で学ぶ
  ラベルでたらめ  学ぶときの声を、でたらめな概念にすり替える（覚え方そのものの対照）
  皮質から見張る  舞台ではなく皮質を見張る（自己モデルに舞台が要るか）
  見張りを切る    完全版で学んだあと、テストで見張りの入力だけ切る

    python experiments/self_model.py --seed 0
    python experiments/self_model.py --seed 0 --train 1 --test 0.5   # 動作確認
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
from brain.core.monologue import Monologue  # noqa: E402
from brain.core.selfmodel import SelfConfig, SelfModel  # noqa: E402
from brain.core.thinker import Thinker  # noqa: E402
import r1_spontaneous as r1  # noqa: E402

WIN = 20


def train(th: Thinker, sm: SelfModel, ms: int, rng: np.random.Generator, shuffle: bool,
          teach_ms: int = 60) -> int:
    queue: list[int] = []
    left = [0]
    n_words = [0]

    def on_say(u):
        for w in u.words:
            queue.append(int(rng.integers(th.m)) if shuffle else th.index[w])
            n_words[0] += 1

    def on_step(sc, sg):
        if queue:
            sm.teacher = queue[0]
            left[0] += 1
            if left[0] >= teach_ms:
                queue.pop(0)
                left[0] = 0
        else:
            sm.teacher = None
        sm.step(sc, sg)

    sm.learn = True
    Monologue(th).run(ms, on_step=on_step, on_say=on_say)
    sm.learn = False
    sm.teacher = None
    return n_words[0]


def test(th: Thinker, sm: SelfModel, ms: int, s_hz: float = 20.0, g_hz: float = 40.0) -> dict:
    hits = answered = windows = 0
    chance = []
    ok_concepts: set[int] = set()
    said: set[int] = set()
    for _ in range(ms // WIN):
        cg = np.zeros(th.m)
        cs = np.zeros(th.m)
        for _t in range(WIN):
            sc, sg = th.step(0.0)
            ns = sm.step(sc, sg)
            if sg.any():
                cg += np.bincount(th.of_g[sg], minlength=th.m)
            if ns.any():
                cs += np.bincount(sm.of_s[ns], minlength=th.m)
        truth = set(np.flatnonzero(cg / th.cfg.kg / WIN * 1000 >= g_hz).tolist())
        if not truth:
            continue
        windows += 1
        hz_s = cs / sm.cfg.ks / WIN * 1000
        if hz_s.max() >= s_hz:
            ans = int(hz_s.argmax())
            answered += 1
            said.add(ans)
            chance.append(len(truth) / th.m)
            if ans in truth:
                hits += 1
                ok_concepts.add(ans)
    return {
        "windows": windows,
        "answer_rate": answered / windows if windows else 0.0,
        "accuracy": hits / answered if answered else 0.0,
        "chance": float(np.mean(chance)) if chance else 0.0,
        "concepts_answered": len(said),
        "concepts_correct": len(ok_concepts),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=float, default=5.0, help="学ぶ時間 [分]")
    ap.add_argument("--test", type=float, default=2.0, help="テストの時間 [分]")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    eps = r1.load_episodes(ROOT / "data" / "experiences.txt")
    r1.EPISODES[:] = eps
    base = r1.learn(eps, a.epochs, a.seed)
    tr, te = int(a.train * 60000), int(a.test * 60000)
    out = {}
    trained_full = None
    for name in ["完全版", "ラベルでたらめ", "皮質から見張る", "見張りを切る"]:
        t0 = time.perf_counter()
        if name == "見張りを切る":
            th, sm = copy.deepcopy(trained_full)
            sm.connected = False
            n_words = out["完全版"]["words_heard"]
        else:
            th = copy.deepcopy(base)
            sm = SelfModel(th, SelfConfig(seed=a.seed, source="cortex" if name == "皮質から見張る" else "stage"))
            n_words = train(th, sm, tr, np.random.default_rng(a.seed), shuffle=(name == "ラベルでたらめ"))
            if name == "完全版":
                trained_full = copy.deepcopy((th, sm))
        res = test(th, sm, te)
        res["words_heard"] = n_words
        res["wall_s"] = time.perf_counter() - t0
        out[name] = res
        print(f"[{name}] seed{a.seed}  当たり {res['accuracy']:.0%}（偶然なら{res['chance']:.0%}）  "
              f"答えた割合 {res['answer_rate']:.0%}  答えた概念 {res['concepts_answered']}  "
              f"正しく答えられた概念 {res['concepts_correct']}  学んだことば {n_words}語  "
              f"計算 {res['wall_s']:.0f}秒", flush=True)
    (ROOT / "results" / f"self_seed{a.seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
