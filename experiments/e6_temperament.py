"""実験E6：同じ経験をした個体でも、気質がちがうと考え方の「くせ」がちがい、それが安定しているか（R9, H4）。

計画書の H4「人格 = 生まれつきの気質 × 神経修飾物質の基準値 × 経験で育った結合」のうち、
経験（学習ずみの連想）は同じにして、気質だけを変えた6個体を作る。
同じ状態（さみしさ0.5・眠気0.3）で、乱数をかえて2回ずつ40秒考えさせ、
考え方のくせ（下の5つ）を測る。1回目と2回目のくせが同じ個体どうしで似ていれば、
「その個体らしさ」が安定してある、と言える。2回目のくせから1回目の個体を当てる（偶然なら 1/6）。

  くせ：逆戻りの多さ、出てきた概念の種類、話題の速さ、気持ちの言葉の割合、眠い・疲れるの割合

    python experiments/e6_temperament.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import common as C
from brain.core.drives import DriveConfig, Drives, run_with_drives

# 気質：ゆらぎの強さ・飽きやすさ・身体の状態の感じやすさ・退屈しやすさ
TEMPERAMENTS = {
    "おっとり": dict(noise=0.8, a2=0.07, intero=0.6, bored=0.0),
    "せっかち": dict(noise=1.3, a2=0.14, intero=1.0, bored=2.0),
    "さみしがり": dict(noise=1.0, a2=0.10, intero=1.6, bored=0.0),
    "飽きっぽい": dict(noise=1.0, a2=0.18, intero=1.0, bored=1.0),
    "こだわり": dict(noise=0.9, a2=0.05, intero=1.0, bored=0.0),
    "ふつう": dict(noise=1.0, a2=0.10, intero=1.0, bored=0.0),
}
FEEL = ["さみしい", "嬉しい", "楽しい", "悲しい", "悔しい", "怒る", "好き", "落ち着く", "気持ちいい"]
TIRED = ["眠い", "疲れる"]


def style(th, g_hz, met):
    on = g_hz >= 40.0
    tot = max(on.sum(), 1)
    feel = [th.index[w] for w in FEEL if w in th.index]
    tired = [th.index[w] for w in TIRED]
    return [met.get("repeat_rate", 0.0), met.get("unique_concepts", 0) / 100, met.get("topics_per_min", 0) / 200,
            float(on[:, feel].sum() / tot), float(on[:, tired].sum() / tot)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="学習ずみの連想（経験）の個体番号")
    ap.add_argument("--sec", type=float, default=40.0)
    a = ap.parse_args()
    ms = int(a.sec * 1000)
    rows = {}
    for name, t in TEMPERAMENTS.items():
        rows[name] = []
        for session in (1, 2):
            th = C.load_thinker(a.seed, run_seed=1000 * session + len(rows))
            th.noise_scale = t["noise"]
            th.G.p.a2_inc = t["a2"]
            dr = Drives(th, DriveConfig(intero_mv=100.0 * t["intero"], intero_gain=t["intero"],
                                        boredom_gain=t["bored"], base_noise=t["noise"]))
            dr.body.update({"さみしさ": 0.5, "眠気": 0.3})
            dr.apply()
            r = run_with_drives(th, dr, ms)
            met, T = C.measure(th, r["g_hz"])
            s = style(th, r["g_hz"], met)
            rows[name].append({"style": s, "topics": [" ".join(th.concepts[c] for c in tt.order[:5]) for tt in T[:8]]})
            print(f"[{name} {session}回目] くせ " + " ".join(f"{v:.2f}" for v in s), flush=True)
    names = list(rows)
    S1 = np.array([rows[n][0]["style"] for n in names])
    S2 = np.array([rows[n][1]["style"] for n in names])
    mu, sd = np.vstack([S1, S2]).mean(0), np.vstack([S1, S2]).std(0) + 1e-9
    Z1, Z2 = (S1 - mu) / sd, (S2 - mu) / sd
    D = ((Z2[:, None, :] - Z1[None, :, :]) ** 2).sum(-1)
    hit = float(np.mean(D.argmin(axis=1) == np.arange(len(names))))
    within = float(np.mean([np.linalg.norm(Z1[i] - Z2[i]) for i in range(len(names))]))
    between = float(np.mean([np.linalg.norm(Z1[i] - Z2[j]) for i in range(len(names)) for j in range(len(names)) if i != j]))
    print(f"2回目のくせから個体を当てた割合 {hit:.0%}（偶然 {1 / len(names):.0%}）  同じ個体の距離 {within:.2f} / ちがう個体 {between:.2f}")
    out = {"seed": a.seed, "sec": a.sec, "temperaments": TEMPERAMENTS, "rows": rows,
           "identify_accuracy": hit, "chance": 1 / len(names), "dist_within": within, "dist_between": between,
           "style_names": ["逆戻り", "種類/100", "話題の速さ/200", "気持ちの言葉", "眠い・疲れる"]}
    (C.ROOT / "results" / f"e6_temperament_seed{a.seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
