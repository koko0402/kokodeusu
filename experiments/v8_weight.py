"""語順・結びつきの細胞の効きを強めると（同じ発火を r 回数える）、10択と主語入れ替えへの反応が変わるか。

    python experiments/v8_weight.py --r 3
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


def boost(fired, V, r):
    ptr, K = fired
    rep = np.where(K >= V, r, 1)
    own = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    n = np.bincount(own, weights=rep, minlength=len(ptr) - 1).astype(np.int64)
    return np.concatenate([[0], np.cumsum(n)]), np.repeat(K, rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=3)
    a = ap.parse_args()
    from brain.core.flow import FlowField
    from experiments.v4_train import train
    from experiments.v6_field import hard_ten
    from experiments.v7_more_data import build
    utts, dlg, P, _, va, te, cells, fired, info, z = build("")
    fb = boost(fired, cells.V, a.r)
    f = FlowField(cells.n, seed=0)
    train(f, fb, P, dlg)
    out = {f"語順・結びつき×{a.r}": {"調整用": hard_ten(f, fb, utts, va, dlg), "試験": hard_ten(f, fb, utts, te, dlg)}}
    print(out, flush=True)
    p = R / "v8_weight.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(out)
    p.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
