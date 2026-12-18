"""案5：PCI を真似た「意識レベル計」で、回路の状態ごとの反応の複雑さを比べる。

状態
  完全版        P1 の考える回路そのまま（いわば「覚醒」）
  ループなし    舞台 → 皮質の放送を切る
  舞台なし      考えの舞台そのものを外す
  疲れなし      短期抑圧と発火順応を外す（1つの考えに固まる）
  ゆらぎ1/3     自発的なゆらぎを 1/3 にする（眠りの代わりの、ごく粗い見立て）

予想（人間の PCI からの類推）：完全版がいちばん高く、舞台なし・ループなしは
反応が局所で終わって低い。疲れなしは反応が一様になって低い。

    python experiments/pci_meter.py --seed 0
    python experiments/pci_meter.py --seed 0 --trials 5   # 動作確認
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
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402
from brain.measure.pci import diversity, measure  # noqa: E402
import r1_spontaneous as r1  # noqa: E402

STATES = ["完全版", "ループなし", "舞台なし", "疲れなし", "ゆらぎ1/3"]


def build(base: Thinker, name: str, seed: int) -> Thinker:
    cfg = ThinkerConfig(**{**base.cfg.__dict__, "seed": seed})
    if name == "疲れなし":
        cfg.u_std, cfg.a_inc_g = 0.0, 0.0
    th = Thinker(base.concepts, cfg)
    th.assoc.w[:] = base.assoc.w
    if name == "ループなし":
        th.loop = False
    elif name == "舞台なし":
        th.workspace = False
    elif name == "ゆらぎ1/3":
        th.noise_scale = 1 / 3
    th.run(5000)  # 5秒ならしてから測る
    return th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--pulse", type=float, default=30.0, help="刺激の強さ [mV]")
    ap.add_argument("--states", type=str, default=",".join(STATES))
    ap.add_argument("--spont-s", type=float, default=60.0, help="多様さを測る自発活動の長さ [秒]")
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    eps = r1.load_episodes(ROOT / "data" / "experiences.txt")
    r1.EPISODES[:] = eps
    base = r1.learn(eps, a.epochs, a.seed)
    out = {}
    for name in a.states.split(","):
        t0 = time.perf_counter()
        th = build(base, name, a.seed)
        spont = th.run(int(a.spont_s * 1000))  # 刺激なしで動かして、考えの流れの多様さを測る
        div = diversity(spont["winner"], th.m)
        res = measure(th, a.trials, np.random.default_rng(1000 + a.seed), pulse_mv=a.pulse)
        res["diversity"] = div
        res["ignited_fraction"] = float((spont["winner"] >= 0).mean())
        res["wall_s"] = time.perf_counter() - t0
        out[name] = res
        print(f"[{name}] 刺激{a.pulse:g}mV seed{a.seed}  PCI {res['pci']:.3f}（±{res['pci_sd']:.3f}）  "
              f"多様さ {res['diversity']:.3f}  届いた概念 {res['spread']:.1f}/{th.m}  反応の長さ {res['duration_ms']:.0f}ms  "
              f"計算 {res['wall_s']:.0f}秒", flush=True)
    (ROOT / "results" / f"pci{a.tag}_seed{a.seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
