"""何日も続けて暮らす実験：起きて経験する → ひとりで考える → 眠る、を毎日くり返す。

毎日の流れ
  朝   その日の出来事を1回ずつ経験する（海馬と皮質が覚える）
  昼   入力なしで独り言を言いながら考える（何を考えたかを記録）
  夜   眠る（海馬の再生で皮質へ移す）。海馬の記憶は一晩で半分ほど薄れる
  毎朝 それまでに経験した全部の出来事について、思い出しテストをする

見たいこと
  ・日がたっても昔の日の出来事を思い出せるか（記憶が積み重なるか）
  ・最近の出来事が独り言に出てくるか（経験で考えることが変わるか）

    python experiments/days.py --quick
    python experiments/days.py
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
sys.path.insert(0, str(ROOT / "experiments"))
from brain.core.hippocampus import MemoryBrain  # noqa: E402
from brain.core.monologue import Monologue  # noqa: E402
from brain.core.thinker import ThinkerConfig  # noqa: E402
import p2_sleep as P  # noqa: E402
import r1_spontaneous as R  # noqa: E402


def load_days(path: Path) -> list[list[list[str]]]:
    days: list[list[list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            days.append([])
        elif line.strip() and not line.startswith("#"):
            days[-1].append(line.split())
    return days


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sleep-s", type=float, default=60.0)
    ap.add_argument("--think-s", type=float, default=20.0)
    ap.add_argument("--interleave", action="store_true")
    ap.add_argument("--hippo-keep", type=float, default=0.5, help="一晩で海馬の記憶が残る割合")
    a = ap.parse_args()
    base = R.load_episodes(ROOT / "data" / "experiences.txt")
    days = load_days(ROOT / "data" / "days.txt")
    if a.quick:
        days, a.sleep_s, a.think_s = days[:2], 10.0, 5.0
    concepts = sorted({w for e in base for w in e} | {w for d in days for e in d for w in e})
    b = MemoryBrain(concepts, ThinkerConfig(seed=a.seed))
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    b.hippo = False
    for _ in range(1 if a.quick else 3):
        for i in rng.permutation(len(base)):
            b.experience(base[i])
    b.hippo = True
    b.assoc.lr = b.cfg.lr * P.CORTEX_SLOW
    print(f"これまでの人生を学習: {time.perf_counter() - t0:.0f}秒")
    old = [base[i] for i in rng.choice(len(base), 12, replace=False)]

    log = []
    seen: list[list[list[str]]] = []
    for d, eps in enumerate(days, start=1):
        for ep in eps:
            b.experience(ep)
        seen.append(eps)
        new_words = {w for e in eps for w in e} - {w for e in base for w in e}
        # 昼：独り言
        m = Monologue(b)
        talk = m.run(int(a.think_s * 1000))
        said = [w for u in talk for w in u.words]
        frac_new = float(np.mean([w in new_words for w in said])) if said else 0.0
        # 夜：眠る
        b.sleep(int(a.sleep_s * 1000), interleave=a.interleave)
        b.hproj.w *= a.hippo_keep
        # 翌朝：思い出しテスト（その日まで全部）
        by_day = [P.recall_score(b, s) for s in seen]
        row = {"day": d, "recall_by_day": by_day, "old": P.recall_score(b, old),
               "talk_new_word_frac": frac_new, "talk": [" ".join(u.words) for u in talk[:8]]}
        log.append(row)
        print(f"{d}日目の翌朝  各日の出来事を思い出せた割合: "
              + " ".join(f"{i + 1}日目 {v:.0%}" for i, v in enumerate(by_day))
              + f" / 昔 {row['old']:.0%} / 昼の独り言のうち今日の新しい言葉 {frac_new:.0%}")
        print("   昼の独り言: " + " / ".join(row["talk"][:5]))
    tag = ("quick" if a.quick else f"seed{a.seed}") + ("_inter" if a.interleave else "")
    (ROOT / "results" / f"days_{tag}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
