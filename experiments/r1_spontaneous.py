"""R1 の検証：入力が何もない状態で、考えが止まらず・暴走もせず・連想に沿って続くか。

手順
  1. data/experiences.txt の出来事を3周聞かせて、概念どうしの連想を学習する
  2. 入力を一切与えずに、決めた時間だけ自由に動かす
  3. 「舞台で燃えた概念の列（考えの流れ）」を記録して数値にする
  4. 対照実験：ループを切る / 舞台をなくす / 疲れ（短期抑圧・順応）をなくす / ゆらぎをなくす

    python experiments/r1_spontaneous.py                 # 本番（完全版10分＋対照2分ずつ）
    python experiments/r1_spontaneous.py --quick         # 動作確認（短時間）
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
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402


EPISODES: list[list[str]] = []


def load_episodes(path: Path) -> list[list[str]]:
    return [l.split() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def learn(episodes, epochs: int, seed: int) -> Thinker:
    concepts = sorted({w for e in episodes for w in e})
    th = Thinker(concepts, ThinkerConfig(seed=seed))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(episodes)):
            th.experience(episodes[i])
    th.reset_activity()
    return th


def analyse(th: Thinker, r: dict) -> dict:
    win = r["winner"]
    seq, dwell, cur, run = [], [], -2, 0
    for w in win:
        if w == cur:
            run += 1
            continue
        if cur >= 0:
            dwell.append(run)
        cur, run = w, 1
        if w >= 0 and (not seq or seq[-1] != w):
            seq.append(int(w))
    if cur >= 0:
        dwell.append(run)
    A = th.concept_assoc()
    top = np.argsort(-A, axis=1)[:, :5]
    tr = list(zip(seq, seq[1:]))
    follow = float(np.mean([b in top[a] for a, b in tr])) if tr else 0.0
    # 経験の中で実際に一緒に出てきた組か（学習結果ではなく、元の経験と照合する）
    co = np.zeros((th.m, th.m), dtype=bool)
    for e in EPISODES:
        ids = [th.index[w] for w in e]
        for i in ids:
            co[i, ids] = True
    np.fill_diagonal(co, False)
    follow_exp = float(np.mean([co[a, b] for a, b in tr])) if tr else 0.0
    chance_exp = float(co.sum(axis=1).mean() / (th.m - 1))
    per_min = len(r["winner"]) * r["window"] / 60000
    minutes = int(np.ceil(per_min))
    wpm = 60000 // r["window"]
    ign_by_min = [float((win[i * wpm:(i + 1) * wpm] >= 0).mean()) for i in range(minutes)]
    # 同じ2つを行ったり来たりしている割合（考えが堂々めぐりしていないか）
    pingpong = float(np.mean([seq[i] == seq[i + 2] for i in range(len(seq) - 2)])) if len(seq) > 2 else 0.0
    return {
        "minutes": round(per_min, 2),
        "ignited_fraction": float((win >= 0).mean()),
        "ignited_by_minute": ign_by_min,
        "thoughts": len(seq),
        "thoughts_per_min": len(seq) / per_min,
        "unique_concepts": len(set(seq)),
        "follow_assoc": follow,
        "chance_follow": 5 / (th.m - 1),
        "follow_experience": follow_exp,
        "chance_experience": chance_exp,
        "pingpong": pingpong,
        "mean_dwell_ms": float(np.mean(dwell) * r["window"]) if dwell else 0.0,
        "max_dwell_ms": int(max(dwell) * r["window"]) if dwell else 0,
        "cortex_max_hz": float(r["c_rate"].max()),
        "runaway": bool(r["c_rate"].max() > 100.0),
        "stream": [th.concepts[i] for i in seq[:80]],
    }


def condition(base: Thinker, name: str, ms: int, seed: int) -> tuple[dict, dict]:
    cfg = ThinkerConfig(**{**base.cfg.__dict__, "seed": seed})
    if name == "疲れなし":
        cfg.u_std, cfg.a_inc_g = 0.0, 0.0
    th = Thinker(base.concepts, cfg)
    th.assoc.w[:] = base.assoc.w
    if name == "ループなし":
        th.loop = False
    elif name == "舞台なし":
        th.workspace = False
    kick = None
    if name == "ゆらぎなし":
        th.noise_scale = 0.0
        # ゆらぎがないと何も始まらないので、最初の50msだけ1つの概念を外から押す
        idx = th.of_c == th.index["朝"]
        kick = lambda t: np.where(idx, 30.0, 0.0).astype(np.float32) if t < 50 else 0.0  # noqa: E731
    t0 = time.perf_counter()
    r = th.run(ms, ext_fn=kick)
    res = analyse(th, r)
    res["wall_s"] = time.perf_counter() - t0
    return res, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-min", type=float, default=10.0)
    ap.add_argument("--ablation-min", type=float, default=2.0)
    a = ap.parse_args()
    full_ms = int((0.2 if a.quick else a.full_min) * 60000)
    abl_ms = int((0.1 if a.quick else a.ablation_min) * 60000)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    eps = load_episodes(ROOT / "data" / "experiences.txt")
    EPISODES[:] = eps
    t0 = time.perf_counter()
    th = learn(eps, a.epochs, a.seed)
    print(f"学習: {len(eps)}個の出来事 × {a.epochs}周, 概念 {th.m}個, "
          f"ニューロン {th.nc + th.ng:,}個, {time.perf_counter() - t0:.0f}秒")
    np.savez_compressed(out / f"assoc_seed{a.seed}.npz", w=th.assoc.w, concepts=np.array(th.concepts))
    A = th.concept_assoc()
    for w in ["猫", "朝", "夜", "不思議"]:
        i = th.index[w]
        print(f"  {w} から連想: " + "、".join(th.concepts[j] for j in np.argsort(-A[i])[:5]))

    results = {}
    raw = {}
    for name, ms in [("完全版", full_ms), ("ループなし", abl_ms), ("舞台なし", abl_ms),
                     ("疲れなし", abl_ms), ("ゆらぎなし", abl_ms)]:
        res, r = condition(th, name, ms, a.seed)
        results[name] = res
        raw[name] = r
        print(f"\n[{name}] {res['minutes']}分 / 計算 {res['wall_s']:.0f}秒")
        print(f"  考えが燃えていた時間 {res['ignited_fraction']:.0%}  考えの数 {res['thoughts']}（毎分{res['thoughts_per_min']:.0f}）"
              f"  連想に沿った割合 {res['follow_assoc']:.0%}（偶然なら{res['chance_follow']:.0%}）"
              f"  経験どおりの割合 {res['follow_experience']:.0%}（偶然なら{res['chance_experience']:.0%}）")
        print(f"  行ったり来たり {res['pingpong']:.0%}  1つの考えの長さ 平均{res['mean_dwell_ms']:.0f}ms 最長{res['max_dwell_ms']}ms"
              f"  皮質の最大発火率 {res['cortex_max_hz']:.1f}Hz {'暴走' if res['runaway'] else ''}")
        print("  " + " → ".join(res["stream"][:30]))
    (out / f"r1_seed{a.seed}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    np.savez_compressed(out / f"r1_raw_seed{a.seed}.npz",
                        **{f"{k}_winner": v["winner"] for k, v in raw.items()},
                        **{f"{k}_crate": v["c_rate"] for k, v in raw.items()},
                        full_g_hz=raw["完全版"]["g_hz"][:3000], concepts=np.array(th.concepts))


if __name__ == "__main__":
    main()
