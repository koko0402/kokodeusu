"""文と文のつながりの細胞（brain/core/relation.py）を学ばせて比べる。

    python experiments/v6_relation.py           # 学習と難しい10択（約10分）→ results/v6_relation.npz, v6_relation.json
    python experiments/v6_relation.py --blind   # ふつうの返事を新しい200場面で作り、目隠しの表を出す（約30分）

難しい10択: 本当の返事を、同じ会話のほかの発言9つ（同じ人・同じ話題）と比べて選べるか。
意味の場だけ／つながりの細胞だけ／両方で比べる。両方のときの混ぜ方 w は調整用の会話で決める。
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
R = ROOT / "results"


def train(rel, utts, P, dlg, epochs=3, lr=200.0, batch=1024, seed=0):
    from experiments.v4_train import replay_order
    rng = np.random.default_rng(seed)
    t = time.time()
    for ep in range(epochs):
        o, ls = replay_order(P, dlg, rng), []
        for s in range(0, len(o) - batch, batch):
            rows = P[o[s:s + batch]]
            ls.append(rel.learn([utts[r[0]] for r in rows], [utts[r[3]] for r in rows], lr * (1 - ep / epochs)))
        print(f"  つながり {ep + 1}周目 ずれ {np.mean(ls[-100:]):.3f}（{time.time() - t:.0f}秒）", flush=True)


def ten_way(fb, rel, utts, rows, dlg, ws, seed=1):
    """場面ごとに、本当の返事＋同じ会話のほかの発言9つの点を出し、混ぜ方 w ごとに1位が本物の割合を返す。"""
    from experiments.v3_stage1 import ctx
    rng = np.random.default_rng(seed)
    F, G = [], []
    for r in rows:
        same = np.where(dlg == dlg[r[3]])[0]
        same = same[(same != r[3]) & (same != r[0])]
        cands = [utts[r[3]]] + [utts[i] for i in rng.choice(same, 9, replace=len(same) < 9)]
        h = fb.think(*ctx(utts, r))
        F.append(fb.match(h, cands))
        G.append(rel.score(utts[r[0]], cands))
    F, G = np.array(F), np.array(G)
    G = (G - G.mean(1, keepdims=True)) / (G.std(1, keepdims=True) + 1e-6)   # 場面ごとにならす
    F0 = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-6)
    out = {"つながりだけ": float((G.argmax(1) == 0).mean())}
    for w in ws:
        out[f"w={w}"] = float(((F0 + w * G).argmax(1) == 0).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", action="store_true")
    a = ap.parse_args()
    from brain.core.longspeak import SeqSpeaker
    from brain.core.relation import Relation
    from experiments.v3_stage1 import load_corpus
    from experiments.v4_compose import run, setup
    from experiments.v4_train import split
    fb, utts, Va, T, seen, V = setup()
    _, _, dlg, test = load_corpus()
    P = split(utts, dlg, test)[0]
    fb.b.speak = SeqSpeaker.load(fb.b.speak, fb.cells, R / "v5_speak.npz")
    if not a.blind:
        rel = Relation(V)
        train(rel, utts, P, dlg)
        np.savez(R / "v6_relation.npz", **rel.state())
        ws = [0.0, 0.1, 0.2, 0.35, 0.5, 1.0]
        va = ten_way(fb, rel, utts, Va[np.random.default_rng(4).choice(len(Va), 1500, replace=False)], dlg, ws)
        print("調整用", va, flush=True)
        best = max(ws, key=lambda w: va[f"w={w}"])
        te = ten_way(fb, rel, utts, T[np.random.default_rng(5).choice(len(T), 3000, replace=False)], dlg, [0.0, best])
        print("試験", te, flush=True)
        (R / "v6_relation.json").write_text(json.dumps({"調整用": va, "選んだ w": best, "試験": te},
                                                        ensure_ascii=False, indent=1), encoding="utf-8")
        return
    # 目隠し：ふつうの返事（思い出し＋組み立て）を、つながりの細胞なし／ありで作る
    from experiments.v3_stage1 import ctx
    res0 = json.loads((R / "v6_relation.json").read_text(encoding="utf-8"))
    fb.rel = Relation.load(V, np.load(R / "v6_relation.npz"))
    rows = T[np.random.default_rng(41).choice(len(T), 200, replace=False)]
    out = run(fb, utts, rows, seen, V, {"つながりなし": ("mix", 5.0)})
    fb.w_rel = float(res0["選んだ w"])      # 10択と同じ混ぜ方（候補どうしのばらつきでならして足す）
    out.update(run(fb, utts, rows, seen, V, {"つながりあり": ("mix", 5.0)}))
    g = np.random.default_rng(42)
    wrong = T[g.choice(len(T), len(rows), replace=False)]
    table, key, k = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t場面\t出どころ"], 0
    same = 0
    for i, r in enumerate(rows):
        h, m, _ = ctx(utts, r)
        x, y = out["つながりなし"]["返事"][i], out["つながりあり"]["返事"][i]
        same += x == y
        opts = [("なし", x), ("あり", y), ("でたらめ", fb.b.text(utts[wrong[i][3]]))]
        for j in g.permutation(3):
            table.append(f"{k}\t{fb.b.text(m) if m is not None else ''}\t{fb.b.text(h)}\t{opts[j][1]}")
            key.append(f"{k}\t{i}\t{opts[j][0]}")
            k += 1
    print("同じ返事になった場面", same, flush=True)
    (R / "v6_relation_blind.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v6_relation_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")
    json.dump({k: {a: b for a, b in v.items()} for k, v in out.items()},
              open(R / "v6_relation_replies.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
