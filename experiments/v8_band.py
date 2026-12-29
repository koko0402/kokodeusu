"""外れ具合が「ほどほど」の場面だけで意味の場を学ばせると、10択が上がるかを見る。

    python experiments/v8_band.py

学ぶたびに、1,024場面のまとまりの中で、本当の返事をどれだけ当てられたかの順位をつける。
当たり前すぎる場面（上位）と、外れすぎて直せない場面（下位）を捨て、間の場面だけでシナプスを直す。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
BANDS = [(0.0, 1.0), (0.2, 0.8), (0.0, 0.7), (0.3, 1.0)]


def main():
    from brain.core.flow import FlowField
    from experiments.v4_train import train
    from experiments.v6_field import hard_ten
    from experiments.v7_more_data import build
    utts, dlg, P, _, va, te, cells, fired, info, z = build("")
    out = {}
    for b in BANDS:
        f = FlowField(cells.n, seed=0)
        train(f, fired, P, dlg, band=None if b == (0.0, 1.0) else b)
        name = f"順位 {b[0]:.0%}〜{b[1]:.0%} で学ぶ"
        out[name] = {"調整用": hard_ten(f, fired, utts, va, dlg), "試験": hard_ten(f, fired, utts, te, dlg)}
        print(name, out[name], flush=True)
    (R / "v8_band.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
