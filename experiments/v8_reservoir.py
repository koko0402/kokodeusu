"""残響の層（brain/core/reservoir.py）の発火を意味の場の入力に足して、難しい10択が上がるかを見る。

    python experiments/v8_reservoir.py                 # 語・語順・結びつき＋残響
    python experiments/v8_reservoir.py --only          # 残響の層だけ

比べる相手は、同じ教材・同じ学び方の第4版の意味の場（1つで約44.5%）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="store_true")
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--leak", type=float, default=0.6)
    ap.add_argument("--g", type=float, default=0.8)
    a = ap.parse_args()
    from brain.core.flow import FlowField
    from brain.core.reservoir import Reservoir, join
    from experiments.v4_train import train
    from experiments.v6_field import hard_ten
    from experiments.v7_more_data import build
    utts, dlg, P, _, va, te, cells, fired, info, z = build("")
    tag = f"k{a.k}_l{a.leak}_g{a.g}"
    cache = Path(f"/tmp/v8_res_{tag}.npz")
    res = Reservoir(len(cells.order.wa), k=a.k, leak=a.leak, g_rec=a.g)
    if cache.exists():
        c = np.load(cache)
        rf = (c["p"], c["K"])
    else:
        t = time.time()
        rf = res.hear(utts)
        np.savez(cache, p=rf[0], K=rf[1])
        print(f"残響の層を聞かせた（{time.time() - t:.0f}秒）", flush=True)
    if a.only:
        both, n_in, name = rf, res.N, "残響だけ_" + tag
    else:
        both, n_in, name = join(fired, rf, cells.n), cells.n + res.N, "＋残響_" + tag
    field = FlowField(n_in, d=256, seed=0)
    train(field, both, P, dlg)
    out = {name: {"調整用": hard_ten(field, both, utts, va, dlg), "試験": hard_ten(field, both, utts, te, dlg)}}
    print(out, flush=True)
    f = R / "v8_reservoir.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(out)
    f.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
