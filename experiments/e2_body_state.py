"""実験E2：身体と気持ちの状態で、考える内容が変わるか（仮説 H8）。

同じ脳（学習ずみの連想は同じ）に、眠気・さみしさ・疲れ・好奇心のどれか1つだけを
強くした状態で、入力なしで考えさせる。状態が考えに出るなら
  ・その状態の言葉（「眠い」など）が舞台で燃える時間が増える（自分の状態に気づく）
  ・その言葉と連想でつながった概念の時間も増える（状態に合った話題を考える）
  ・考えの中身だけを見て、どの状態だったかを当てられる（偶然なら 25%）

    python experiments/e2_body_state.py --seed 0
    python experiments/e2_body_state.py --seed 0 --quick
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import common as C
from brain.core.drives import BODY_WORDS, DriveConfig, Drives, run_with_drives


def shares(th, g_hz, maps):
    on = g_hz >= 40.0
    tot = max(on.sum(), 1)
    out = {}
    for state, a in maps.items():
        w = th.index[BODY_WORDS[state]]
        nb = np.argsort(-a)
        nb = [j for j in nb if j != w][:8]     # 連想の強い上位8概念
        out[state] = {"word": float(on[:, w].mean()), "assoc8": float(on[:, nb].sum() / tot)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--levels", type=str, default="0.5,1.0")
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    ms = int((5 if a.quick else a.sec) * 1000)
    levels = [float(x) for x in a.levels.split(",")]
    res = {"seed": a.seed, "sec": ms / 1000, "gain": a.gain, "runs": []}
    conds = [("なし", 0.0)] + [(s, lv) for s in BODY_WORDS for lv in levels]
    for state, lv in conds:
        th = C.load_thinker(a.seed)
        dr = Drives(th, DriveConfig(intero_gain=a.gain))
        if state != "なし":
            dr.body[state] = lv
            dr.apply()
        r = run_with_drives(th, dr, ms)
        met, T = C.measure(th, r["g_hz"])
        row = {"state": state, "level": lv, "shares": shares(th, r["g_hz"], dr._maps),
               "metrics": met, "topics": [" ".join(th.concepts[c] for c in t.order[:6]) for t in T[:12]]}
        res["runs"].append(row)
        s = row["shares"]
        print(f"[{state} {lv}] " + " ".join(f"{BODY_WORDS[k]}:{v['word']:.2f}/{v['assoc8']:.2f}" for k, v in s.items())
              + f"  関係{met.get('follow_topic', 0):.2f} 対照{met.get('null_random_time', 0):.2f} 戻り{met.get('repeat_rate', 0):.2f}",
              flush=True)
    out = C.ROOT / "results" / f"e2_body_seed{a.seed}{a.tag}{'_quick' if a.quick else ''}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
