"""案3の検証：よく舞台に上がる概念ほどしきい値を上げると、考えの偏りは減るか。

P1 では入力なし10分で、118概念のうち実際に考えに出てくるのが一部に偏っていた。
ここでは同じ連想（同じ学習結果）を使って、恒常性ありとなしを同じ条件で比べる。

偏りの物差し
  unique_concepts   10分間に1回でも舞台に上がった概念の数
  effective_n       舞台にいた時間の分布のエントロピーから出す「実質的な概念の数」
                    （全概念が同じ時間なら118、1つだけなら1）
  top10_share       上位10概念が舞台を占めた時間の割合
  follow_experience 考えの移り変わりが経験どおりだった割合（下がりすぎていないかの確認）

    python experiments/r1_homeostasis.py --seed 0              # 本番（各10分）
    python experiments/r1_homeostasis.py --seed 0 --minutes 2  # 短く試す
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
import r1_spontaneous as r1  # noqa: E402


def spread(th: Thinker, r: dict) -> dict:
    win = r["winner"]
    occ = np.bincount(win[win >= 0], minlength=th.m).astype(float)
    p = occ / occ.sum() if occ.sum() else occ
    nz = p[p > 0]
    ent = float(-(nz * np.log(nz)).sum())
    wpm = 60000 // r["window"]
    by_min = [int(len(set(win[i * wpm:(i + 1) * wpm][win[i * wpm:(i + 1) * wpm] >= 0])))
              for i in range(len(win) // wpm)]
    return {
        "effective_n": float(np.exp(ent)),
        "top10_share": float(np.sort(p)[::-1][:10].sum()),
        "never": [th.concepts[i] for i in np.where(occ == 0)[0]],
        "unique_by_minute": by_min,
    }


def run(base: Thinker, eta: float, ms: int, seed: int, hmax: float) -> dict:
    cfg = ThinkerConfig(**{**base.cfg.__dict__, "seed": seed, "homeo_eta": eta, "homeo_max": hmax})
    th = Thinker(base.concepts, cfg)
    th.assoc.w[:] = base.assoc.w
    t0 = time.perf_counter()
    r = th.run(ms)
    res = r1.analyse(th, r)
    res.update(spread(th, r))
    res["eta"] = eta
    res["theta_range_mv"] = [float(th.theta_g.min()), float(th.theta_g.max())]
    res["wall_s"] = time.perf_counter() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--etas", type=str, default="0,3e-6")
    ap.add_argument("--max", type=float, default=4.0, help="しきい値のずれの上限 [mV]")
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    eps = r1.load_episodes(ROOT / "data" / "experiences.txt")
    r1.EPISODES[:] = eps
    base = r1.learn(eps, a.epochs, a.seed)
    ms = int(a.minutes * 60000)
    out = {}
    for eta in [float(x) for x in a.etas.split(",")]:
        res = run(base, eta, ms, a.seed, a.max)
        name = "恒常性なし" if eta == 0 else f"恒常性あり(eta={eta:g}, 上限{a.max:g}mV)"
        out[name] = res
        print(f"[{name}] seed{a.seed} {res['minutes']}分 計算{res['wall_s']:.0f}秒  "
              f"出た概念 {res['unique_concepts']}/{base.m}  実質 {res['effective_n']:.1f}  "
              f"上位10の占有 {res['top10_share']:.0%}  経験どおり {res['follow_experience']:.0%}  "
              f"行ったり来たり {res['pingpong']:.0%}  燃えていた時間 {res['ignited_fraction']:.0%}  "
              f"しきい値のずれ {res['theta_range_mv'][0]:+.1f}〜{res['theta_range_mv'][1]:+.1f}mV", flush=True)
    path = ROOT / "results" / f"homeo{a.tag}_seed{a.seed}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
