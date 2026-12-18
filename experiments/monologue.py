"""独り言の実験：入力なしで考えさせ、話題が変わるたびにそれを言葉にする。

    python experiments/monologue.py --minutes 1 --show 40     # 1分ぶんの独り言を表示
    python experiments/monologue.py --compare                 # 自分の声を聞く/聞かないの比較

学習ずみの連想（results/assoc_seed*.npz）があればそれを使い、なければ学習から始める。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from brain.core.monologue import Monologue  # noqa: E402
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402
import r1_spontaneous as R  # noqa: E402


def load_thinker(seed: int, **cfg) -> Thinker:
    f = ROOT / "results" / f"assoc_seed{seed}.npz"
    if f.exists():
        d = np.load(f)
        th = Thinker(list(d["concepts"]), ThinkerConfig(seed=seed, **cfg))
        th.assoc.w[:] = d["w"]
        return th
    eps = R.load_episodes(ROOT / "data" / "experiences.txt")
    th = R.learn(eps, 3, seed)
    np.savez_compressed(f, w=th.assoc.w, concepts=np.array(th.concepts))
    return Thinker(th.concepts, ThinkerConfig(seed=seed, **cfg)) if cfg else th


def measure(log) -> dict:
    sets = [frozenset(u.words) for u in log]
    rep = [any(len(s & p) >= 3 for p in sets[max(0, i - 5):i]) for i, s in enumerate(sets)]
    words = [w for u in log for w in u.words]
    return {"utterances": len(log), "repeat_rate": float(np.mean(rep)) if rep else 0.0,
            "unique_words": len(set(words))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=30)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    ms = int(a.minutes * 60000)

    if not a.compare:
        m = Monologue(load_thinker(a.seed))
        log = m.run(ms, on_say=lambda u: print(f"{u.t_ms / 1000:6.1f}秒 「{' '.join(u.words)}」")
                    if len([1 for _ in m.log]) <= a.show else None)
        print(measure(log))
        return

    rows = {}
    for name, kw in [("自分の声を聞かない", dict(self_hear=False)),
                     ("自分の声を聞く（弱め）", dict(self_hear=True, hear_mv=10.0)),
                     ("自分の声を聞く（強め）", dict(self_hear=True, hear_mv=20.0))]:
        res = []
        for seed in (0, 1, 2):
            log = Monologue(load_thinker(seed), **kw).run(ms)
            res.append(measure(log))
        rows[name] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
        r = rows[name]
        print(f"{name}: 1分あたり {r['utterances'] / a.minutes:.0f}回話す / "
              f"直前5回と同じ話の割合 {r['repeat_rate']:.0%} / 使った言葉 {r['unique_words']:.0f}種類")
    (ROOT / "results" / "monologue_compare.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
