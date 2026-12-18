"""実験C の続き：体験のあと「目を閉じて」考える回路だけを3分動かし、考えの移り変わりを数える。

sim_life.py の中の30秒では、考えが14回ほどしか移らず数が足りなかったので、ここで長く回す。
体験で覚えた連想（results/life.json の概念どうしの強さ）を、新しい考える回路に入れ直して使う。
  ・入れ直すときは、概念の集団の中のどのニューロンどうしも同じ強さにする（近似。体験中の回路でも
    集団の中の結合はほぼそろっていた：赤→痛いの1本1本は平均の ±15% 程度）

    python experiments/sim_life_think.py       # 5条件 × 6個体 × 3分（4並列で約3分）
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW))
from body.mind import CONCEPTS, Mind  # noqa: E402

RES = HW / "results"


def one(args):
    name, seed, A = args
    th = Mind(seed=seed).th           # 体験中と同じ設定の考える回路
    k = th.cfg.k
    th.assoc.w[:] = np.kron(np.asarray(A) / k, np.ones((k, k))).astype(np.float32)
    o = th.run(180_000)
    seq = [int(x) for x in o["winner"] if x >= 0]
    runs = [seq[0]] if seq else []
    for x in seq[1:]:
        if x != runs[-1]:
            runs.append(x)
    T = np.zeros((th.m, th.m))
    for a, b in zip(runs[:-1], runs[1:]):
        T[a, b] += 1
    return name, seed, T.tolist()


def main() -> None:
    res = json.loads((RES / "life.json").read_text())
    jobs = [(n, int(s), m["assoc"]) for n, per in res["conds"].items() for s, m in per.items()]
    with Pool(4) as p:
        out = p.map(one, jobs)
    think = {}
    for n, s, T in out:
        think.setdefault(n, {})[str(s)] = T
    (RES / "life_think.json").write_text(json.dumps({"concepts": CONCEPTS, "trans": think}, ensure_ascii=False))
    ci = {c: i for i, c in enumerate(CONCEPTS)}
    for n, per in think.items():
        def p(a, b):
            v = []
            for T in per.values():
                row = np.asarray(T)[ci[a]]
                if row.sum() > 0:
                    v.append(row[ci[b]] / row.sum())
            return round(float(np.mean(v)) * 100, 1)
        tot = int(np.mean([np.sum(T) for T in per.values()]))
        print(f"{n}: 赤→痛い {p('赤', '痛い')}%  青→うれしい {p('青', 'うれしい')}%  "
              f"赤→うれしい {p('赤', 'うれしい')}%  青→痛い {p('青', '痛い')}%  （移り変わり 約{tot}回）")


if __name__ == "__main__":
    main()
