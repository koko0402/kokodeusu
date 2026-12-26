"""自分で組み立てた文で返事ができるか（第4版の続き）。

    python experiments/v4_compose.py --tune     # 調整用の会話で、後押しの強さを決める
    python experiments/v4_compose.py            # 試験の会話で比べる → results/v4_compose.json と目隠しの表

比べる返事（どれも「組み立てた文」だけ。記憶にある人の文はそのまま使わない）
    第3版           第3版の脳が組み立てた文（予想野＋話す野＋耳）
    第4版・後押しなし  第4版の意味の場で候補を選ぶが、組み立てるときの後押しはしない
    第4版・後押しあり  組み立てるとき、意味の場が1語ずつ上から後押しする
もう1つ、「思い出し」と「組み立て」を混ぜたふつうの返事で、組み立てた文が選ばれた割合も数える。

測るもの
    話への合い方   意味の場で見た、相手の話と返事の近さ（人の本当の返事の値も目安に出す）
    崩れた文      教材に一度も出てこない2語の並びを含む返事の割合（人の返事でも約3割ある、大まかな目安）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"


def setup(speak=None):
    from brain.core.flowbrain import FlowBrain
    from experiments.v3_stage1 import load_corpus
    from experiments.v4_mood import grow_mood
    from experiments.v4_train import split
    words, utts, dlg, test = load_corpus()
    P, Va, T = split(utts, dlg, test)
    fb = FlowBrain.load(R / "v3_stage1.npz", R / "v4_flow.npz", grow_mood(words, utts, dlg, test))
    if speak:
        z = np.load(speak)
        fb.b.speak.read.W[:] = z["W"]
        fb.b.speak.read.b[:] = z["b"]
    fb.remember(utts, P[:, 3])
    V = len(words)
    seen = np.unique(np.concatenate([u[:-1] * V + u[1:] for u, d in zip(utts, dlg) if not test[d] and len(u) > 1]))
    return fb, utts, Va, T, seen, V


def run(fb, utts, rows, seen, V, conds):
    from experiments.v3_stage1 import ctx

    def broken(s):
        s = np.asarray(s, np.int64)
        s = s[s > 3]
        return len(s) >= 2 and bool((~np.isin(s[:-1] * V + s[1:], seen)).any())

    out = {}
    for name, (kind, beta) in conds.items():
        rec = []
        for i, r in enumerate(rows):
            c = ctx(utts, r)
            fb.mood.m = 0.0
            rng = np.random.default_rng(i)
            if kind == "v3":
                s, route, _ = fb.b.reply(*c, rng=rng, use_mem=False)
            else:
                fb.beta = beta
                s, route, _ = fb.reply(*c, rng=rng, only="組み立て" if kind == "gen" else None)
            h = fb.think(*c)
            rec.append((fb.b.text(s), float(fb.match(h, [s])[0]) if len(s) else 0.0, broken(s), route, len(s)))
        out[name] = {"話への合い方": float(np.mean([x[1] for x in rec])), "崩れた文": float(np.mean([x[2] for x in rec])),
                     "組み立てた文が選ばれた割合": float(np.mean([x[3] == "組み立て" for x in rec])),
                     "平均の長さ": float(np.mean([x[4] for x in rec])), "返事": [x[0] for x in rec]}
        print(name, {k: round(v, 3) for k, v in out[name].items() if k != "返事"}, flush=True)
    human = []
    for r in rows:
        h = fb.think(*ctx(utts, r))
        human.append((float(fb.match(h, [utts[r[3]]])[0]), broken(utts[r[3]])))
    out["人の本当の返事"] = {"話への合い方": float(np.mean([x[0] for x in human])), "崩れた文": float(np.mean([x[1] for x in human]))}
    print("人", out["人の本当の返事"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--speak", default=None, help="話す野の重みを差しかえる（ふだんは results/v4_speak.npz があればそれを使う）")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--betas", default="0,5")
    ap.add_argument("--no-satiate", action="store_true")
    a = ap.parse_args()
    fb, utts, Va, T, seen, V = setup(a.speak)
    fb.satiate = not a.no_satiate
    from experiments.v3_stage1 import ctx
    if a.tune:
        rows = Va[np.random.default_rng(3).choice(len(Va), a.n, replace=False)]
        conds = {f"後押し {b}": ("gen", float(b)) for b in a.betas.split(",")}
        res = run(fb, utts, rows, seen, V, conds)
        for i, r in enumerate(rows[:15]):
            print("相手>", fb.b.text(utts[r[0]])[:50])
            for name in conds:
                print(f"  {name}>", res[name]["返事"][i][:60])
        return
    beta = float(a.betas.split(",")[-1])
    rows = T[np.random.default_rng(21).choice(len(T), a.n, replace=False)]
    conds = {"第3版": ("v3", 0.0), "第4版・後押しなし": ("gen", 0.0), "第4版・後押しあり": ("gen", beta),
             "ふつうの返事（後押しあり）": ("mix", beta)}
    res = run(fb, utts, rows, seen, V, conds)
    res["後押しの強さ"] = beta
    res["相手の発言"] = [fb.b.text(utts[r[0]]) for r in rows]
    res["人の返事"] = [fb.b.text(utts[r[3]]) for r in rows]
    (R / "v4_compose.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # 目隠しの表：第3版の組み立て・第4版の組み立て・人・でたらめを混ぜる
    rng = np.random.default_rng(5)
    wrong = T[rng.choice(len(T), len(rows), replace=False)]
    table, key, k = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t出どころ"], 0
    for i, r in enumerate(rows[:50]):
        h, m, _ = ctx(utts, r)
        opts = [("第3版", res["第3版"]["返事"][i]), ("第4版", res["第4版・後押しあり"]["返事"][i]),
                ("人", fb.b.text(utts[r[3]])), ("でたらめ", fb.b.text(utts[wrong[i][3]]))]
        for j in rng.permutation(4):
            table.append(f"{k}\t{fb.b.text(m) if m is not None else ''}\t{fb.b.text(h)}\t{opts[j][1]}")
            key.append(f"{k}\t{opts[j][0]}")
            k += 1
    (R / "v4_compose_blind.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v4_compose_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")


if __name__ == "__main__":
    main()
