"""実験E3：驚いたことを、あとで自分から考え直して覚えるか（仮説 H9 と「考えて学ぶ」）。

人は予想外のことがあると、あとで何度も思い返し、そのぶんよく覚える。
ここでは、昔の経験から見て予想外の組（「猫」のあとに「泳ぐ」など）を含む出来事を
1回だけ聞かせ、そのあと入力なしで考えさせる。2つのしくみを入れたり切ったりして比べる。

  気になる印（tag）   驚いた組の概念を、考えの舞台で燃えやすくする（drives.py）
  考えて学ぶ（learn） 舞台で一緒に燃えた概念どうしだけ、皮質の連想を少し育てる（thinker.awake_lr）

測るもの
  ・考えている間に、驚いた組の2つが同時に舞台で燃えた時間（考え直した量）
  ・手がかり（組の1つ目）を出したとき、皮質で2つ目が何番目に強く出るか（覚えたか）
  ・驚きを測り直して、予想できるようになったか（解決したか）
  ・副作用：驚いた組と関係ない連想がどれだけ変わったか

    python experiments/e3_surprise.py --seed 0
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import common as C
from brain.core.drives import DriveConfig, Drives, run_with_drives

# 昔の経験（data/experiences.txt）から見て、となりの語が予想外になる出来事。
# どの語も経験ファイルに出てくる語だけで作る（新しい概念は増やさない）。
SURPRISES = [
    ["猫", "泳ぐ", "海"],
    ["雪", "暑い", "不思議"],
    ["星", "甘い", "おいしい"],
    ["コーヒー", "歌う", "楽しい"],
]


def recall_rank(th, cue: str, target: str, cue_ms: int = 150, after_ms: int = 300) -> int:
    """手がかりの概念を皮質で押し、ほかの概念の発火の多さで target が何番目か（1 が最上位）。"""
    ws, th.workspace = th.workspace, False
    cb, th.c_bias = th.c_bias, None
    th.reset_activity()
    on = th.of_c == th.index[cue]
    ext = np.where(on, th.cfg.drive_mv, 0.0).astype(np.float32)
    act = np.zeros(th.m)
    for t in range(cue_ms + after_ms):
        sc, _ = th.step(ext if t < cue_ms else 0.0)
        if sc.any():
            act += np.bincount(th.of_c[sc], minlength=th.m)
    act[th.index[cue]] = -1
    th.workspace, th.c_bias = ws, cb
    th.reset_activity()
    return int((act > act[th.index[target]]).sum()) + 1


def snapshot(th, dr, pairs):
    A = th.concept_assoc()
    return {f"{a}→{b}": {"assoc": float(A[th.index[a], th.index[b]]),
                         "rank": recall_rank(th, a, b),
                         "surprise": dr.surprise(a, b)} for a, b in pairs}, A


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sec", type=float, default=60.0)
    ap.add_argument("--awake-lr", type=float, default=0.1)
    ap.add_argument("--conds", type=str, default="none,tag,learn,full")
    ap.add_argument("--sal-mv", type=float, default=40.0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--merge", action="store_true", help="同じ個体の既存の結果に条件を足して保存する")
    ap.add_argument("--insight-lr", type=float, default=0.5)
    a = ap.parse_args()
    ms = int(a.sec * 1000)
    out = {"seed": a.seed, "sec": a.sec, "awake_lr": a.awake_lr, "episodes": SURPRISES, "conds": {}}
    pairs = [(e[0], e[1]) for e in SURPRISES]
    if a.merge:
        f = C.ROOT / "results" / f"e3_surprise_seed{a.seed}.json"
        if f.exists():
            out["conds"] = json.loads(f.read_text(encoding="utf-8"))["conds"]
    for cond in a.conds.split(","):
        th = C.load_thinker(a.seed)
        tag = cond in ("tag", "full", "focus", "focus_tag", "insight")
        dr = Drives(th, DriveConfig(salience_gain=1.0 if tag else 0.0,
                                    salience_mv=a.sal_mv if tag else 0.0,
                                    focus_one=cond.startswith("focus") or cond == "insight",
                                    insight_lr=a.insight_lr if cond == "insight" else 0.0))
        before_hear = {f"{x}→{y}": dr.surprise(x, y) for x, y in pairs}
        for ep in SURPRISES:
            if tag:
                dr.hear(ep)          # 聞く前の予想と比べて驚きを測り、印をつける
            cb, gg = th.c_bias, th.g_gain
            th.c_bias = th.g_gain = None   # 聞いている間は印の入力を止める（条件で学習量が変わらないように）
            th.experience(ep)
            th.c_bias, th.g_gain = cb, gg
        th.reset_activity()
        if not tag:
            dr.pairs = [(x, y, dr.surprise(x, y)) for x, y in pairs]   # 測り直しのためだけに持つ
        snap0, A0 = snapshot(th, dr, pairs)
        th.awake_lr = a.awake_lr if cond in ("learn", "full", "focus") else 0.0
        r = run_with_drives(th, dr if tag else None, ms)
        th.awake_lr = 0.0
        th.learn_mask = None
        on = r["g_hz"] >= 40.0
        co_on = {f"{x}→{y}": float((on[:, th.index[x]] & on[:, th.index[y]]).mean()) for x, y in pairs}
        words = sorted({th.index[w] for p in pairs for w in p})
        snap1, A1 = snapshot(th, dr, pairs)
        # 副作用：驚いた組の概念を含まない組の連想の変化（合計に対する割合）
        mask = np.ones_like(A0, dtype=bool)
        mask[words, :] = False
        mask[:, words] = False
        side = float(np.abs(A1 - A0)[mask].sum() / max(A0[mask].sum(), 1e-6))
        met, T = C.measure(th, r["g_hz"])
        out["conds"][cond] = {
            "surprise_before_hearing": before_hear, "after_hearing": snap0, "after_thinking": snap1,
            "pair_co_ignition": co_on, "tagged_time_share": float(on[:, words].sum() / max(on.sum(), 1)),
            "side_effect_rel": side, "metrics": met,
            "focus_done": [f"{x}→{y}" for x, y, _ in dr.done_focus] if tag else [],
            "focus_gave_up": [f"{x}→{y}" for x, y, _ in dr.gave_up] if tag else [],
            "topics": [" ".join(th.concepts[c] for c in t.order[:6]) for t in T[:15]],
        }
        print(f"[{cond}] 組が同時に燃えた時間 " + " ".join(f"{k}:{v:.3f}" for k, v in co_on.items()), flush=True)
        print("   思い出しの順位 聞いた直後→考えた後 " + " ".join(
            f"{k}:{snap0[k]['rank']}→{snap1[k]['rank']}" for k in snap0), flush=True)
        print("   驚き " + " ".join(f"{k}:{snap0[k]['surprise']:.2f}→{snap1[k]['surprise']:.2f}" for k in snap0)
              + f"  関係ない連想の変化 {side:.1%}  驚いた概念の時間 {out['conds'][cond]['tagged_time_share']:.2f}", flush=True)
    (C.ROOT / "results" / f"e3_surprise_seed{a.seed}{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
