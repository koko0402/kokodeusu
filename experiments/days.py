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
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from brain.core.hippocampus import HippoConfig, MemoryBrain  # noqa: E402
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
    ap.add_argument("--rest", action="store_true", help="昼に海馬の覚醒時リプレイを入れる")
    ap.add_argument("--stable-ms", type=int, default=200, help="独り言にするのに必要な、話題が続く長さ")
    ap.add_argument("--gate", action="store_true", help="睡眠中は海馬が再生している概念だけ皮質が学習する")
    ap.add_argument("--rest-gain", type=float, default=1.0, help="昼の再生で海馬→皮質を何倍にするか")
    ap.add_argument("--nov-mv", type=float, default=0.0, help="新しさの信号の強さ（mV）")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hippo-keep", type=float, default=0.5, help="一晩で海馬の記憶が残る割合")
    a = ap.parse_args()
    base = R.load_episodes(ROOT / "data" / "experiences.txt")
    days = load_days(ROOT / "data" / "days.txt")
    if a.quick:
        days, a.sleep_s, a.think_s = days[:2], 10.0, 5.0
    concepts = sorted({w for e in base for w in e} | {w for d in days for e in d for w in e})
    rng = np.random.default_rng(a.seed)
    cache = ROOT / "results" / f"days_base_{'quick' if a.quick else 'full'}_seed{a.seed}.pkl"
    if cache.exists():
        b = pickle.loads(cache.read_bytes())
        hc = HippoConfig()                # 保存後に増えた設定項目を既定値で補う
        hc.__dict__.update(b.hc.__dict__)
        b.hc = hc
        rng.permutation(len(base))
        if not a.quick:
            rng.permutation(len(base)); rng.permutation(len(base))
        print("これまでの人生: 保存済みの脳を読み込み")
    else:
        b = MemoryBrain(concepts, ThinkerConfig(seed=a.seed))
        t0 = time.perf_counter()
        b.hippo = False
        for _ in range(1 if a.quick else 3):
            for i in rng.permutation(len(base)):
                b.experience(base[i])
        b.hippo = True
        b.assoc.lr = b.cfg.lr * P.CORTEX_SLOW
        cache.write_bytes(pickle.dumps(b))
        print(f"これまでの人生を学習: {time.perf_counter() - t0:.0f}秒")
    old = [base[i] for i in rng.choice(len(base), 12, replace=False)]
    b.hc.gate_sleep = a.gate
    b.hc.nov_mv = a.nov_mv
    # これまでの人生の概念は「見慣れたもの」。新しさの印は消しておく
    b.seen = np.zeros(b.m, dtype=np.float32)
    for e in base:
        for w in e:
            b.seen[b.index[w]] += 1 if a.quick else 3
    b.novelty = np.zeros(b.m, dtype=np.float32)
    b.h_tr = np.zeros(b.m, dtype=np.float32)
    # 昔の出来事を「手がかりの語が新しい日にも出てくるもの」と「出てこないもの」に分ける。
    # 前者は新しい出来事と手がかりを取り合うので、思い出しにくくなって当然（干渉）。
    day_words = {w for d in days for e in d for w in e}
    old_shared = [e for e in old if e[0] in day_words]
    old_alone = [e for e in old if e[0] not in day_words]

    def cortex_only(eps):
        h = b.hippo
        b.hippo = False
        s = P.recall_score(b, eps)
        b.hippo = h
        return s

    log = []
    seen: list[list[list[str]]] = []
    for d, eps in enumerate(days, start=1):
        for ep in eps:
            b.experience(ep)
        seen.append(eps)
        new_words = {w for e in eps for w in e} - {w for e in base for w in e}
        # 昼：独り言
        w_hc = b.hc.w_hc
        if a.rest:
            b.rest(True)
            b.hc.w_hc = w_hc * a.rest_gain
        m = Monologue(b, stable_ms=a.stable_ms)
        talk = m.run(int(a.think_s * 1000))
        b.rest(False)
        b.hc.w_hc = w_hc
        said = [w for u in talk for w in u.words]
        frac_new = float(np.mean([w in new_words for w in said])) if said else 0.0
        # 夜：眠る
        b.sleep(int(a.sleep_s * 1000), interleave=a.interleave)
        b.hproj.w *= a.hippo_keep
        # 翌朝：思い出しテスト（その日まで全部）
        by_day = [P.recall_score(b, s) for s in seen]
        row = {"day": d, "recall_by_day": by_day, "old": P.recall_score(b, old),
               "old_shared_cue": P.recall_score(b, old_shared), "old_alone_cue": P.recall_score(b, old_alone),
               "cortex_by_day": [cortex_only(s) for s in seen], "cortex_old": cortex_only(old),
               "old_shared_cue2": P.recall_score2(b, old_shared), "old_alone_cue2": P.recall_score2(b, old_alone),
               "talk_new_word_frac": frac_new, "talk": [" ".join(u.words) for u in talk[:8]]}
        log.append(row)
        print(f"{d}日目の翌朝  各日の出来事を思い出せた割合: "
              + " ".join(f"{i + 1}日目 {v:.0%}" for i, v in enumerate(by_day))
              + f" / 昔 {row['old']:.0%}（手がかりが新しい日と重なる {row['old_shared_cue']:.0%}・重ならない {row['old_alone_cue']:.0%}）"
              + f" / 昼の独り言のうち今日の新しい言葉 {frac_new:.0%}")
        print(f"   昔・手がかり2語で: 重なる {row['old_shared_cue2']:.0%}・重ならない {row['old_alone_cue2']:.0%}")
        print("   皮質だけで: " + " ".join(f"{i + 1}日目 {v:.0%}" for i, v in enumerate(row["cortex_by_day"]))
              + f" / 昔 {row['cortex_old']:.0%}")
        print("   昼の独り言: " + " / ".join(row["talk"][:5]))
    tag = ("quick" if a.quick else f"seed{a.seed}") + ("_inter" if a.interleave else "") + a.tag
    (ROOT / "results" / f"days_{tag}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
