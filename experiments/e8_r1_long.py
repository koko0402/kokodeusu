"""実験E8の追加：かたまりを小さくした脳（w_cg=1.5）でも、P1 の関門「入力なしで10分考え続ける」を満たすか。

    KOKO_CFG='{"w_cg":1.5}' python experiments/e8_r1_long.py 0
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

seed = int(sys.argv[1])
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
th = C.load_thinker(seed)
r = th.run(int(minutes * 60000))
g = r["g_hz"]
per_min = []
for k in range(int(minutes)):
    seg = g[k * 3000:(k + 1) * 3000]
    met, _ = C.measure(th, seg)
    per_min.append({"ignited": float((seg.max(axis=1) >= 40).mean()), "topics": met.get("topics"),
                    "follow": met.get("follow_topic"), "null": met.get("null_random_time"),
                    "repeat": met.get("repeat_rate"), "unique": met.get("unique_concepts")})
met, _ = C.measure(th, g)
out = {"seed": seed, "minutes": minutes, "cfg": {"w_cg": th.cfg.w_cg},
       "ignited_fraction": float((g.max(axis=1) >= 40).mean()), "cortex_max_hz": float(r["c_rate"].max()),
       "unique_concepts": met.get("unique_concepts"), "follow": met.get("follow_topic"),
       "null": met.get("null_random_time"), "repeat": met.get("repeat_rate"), "per_minute": per_min}
print(json.dumps({k: v for k, v in out.items() if k != "per_minute"}, ensure_ascii=False))
(C.ROOT / "results" / f"e8_r1_long_seed{seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
