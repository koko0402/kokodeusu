"""実験E10の準備：経験ファイル data/experiences_plus.txt（さみしい・知りたいの出来事を14個足したもの）を
3周学んだ脳を作り、results/assoc_plus_seed{seed}.npz に保存する。概念の数（118）は変えない。

    python experiments/learn_plus.py 0
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

seed = int(sys.argv[1])
eps = C.load_episodes(C.ROOT / "data" / "experiences_plus.txt")
th = C.learn(eps, 3, seed)
base = list(np.load(C.ROOT / "results" / f"assoc_seed{seed}.npz")["concepts"])
assert th.concepts == base, "概念の並びが元の脳と違う"
np.savez_compressed(C.ROOT / "results" / f"assoc_plus_seed{seed}.npz", w=th.assoc.w, concepts=np.array(th.concepts))
print("saved", seed)
