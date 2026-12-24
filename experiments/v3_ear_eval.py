"""耳（自分の文を聞いて確かめる）の効果を測る。学習に使っていない会話で、耳あり／なしを比べる。

    python experiments/v3_ear_eval.py

崩れた文の目安：教材の中で一度も出てこない「2語の並び」を含む返事の割合
（脳はこの数を知らない。測るためだけに使う）。
出どころを隠した表 results/v3_ear_blind.tsv も書く（噛み合ったかを目で判定する用）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import EOS, MimicBrain  # noqa: E402
from experiments.v3_stage1 import MODEL, ctx, load_corpus, pairs  # noqa: E402

EAR = ROOT / "results" / "v3_ear.npz"
OUT = ROOT / "results" / "v3_ear_eval.json"


def main(n=200):
    words, utts, dlg, test = load_corpus()
    V = len(words)
    brain = MimicBrain.load(MODEL)
    brain.load_ear(EAR)
    seen = np.unique(np.concatenate([u[:-1] * V + u[1:] for i, u in enumerate(utts)
                                     if not test[dlg[i]] and len(u) > 1]))
    T = pairs(utts, dlg, test)
    rows = T[np.random.default_rng(7).choice(len(T), n, replace=False)]

    def broken(s):
        s = np.asarray(s, np.int64)
        s = s[s > EOS]
        if len(s) < 2:
            return False
        return bool((~np.isin(s[:-1] * V + s[1:], seen)).any())

    res, outs = {}, {}
    for name, use in (("耳なし", False), ("耳あり", True)):
        rng = np.random.default_rng(3)
        out, drop = [], 0
        for r in rows:
            info = {}
            s, route, _ = brain.reply(*ctx(utts, r), rng=rng, use_ear=use, info=info)
            drop += info.get("捨てた", 0)
            out.append((s, route))
        outs[name] = out
        res[name] = {
            "崩れた文の割合": float(np.mean([broken(s) for s, _ in out])),
            "組み立てた文の割合": float(np.mean([rt in ("組み立て", "言い直し") for _, rt in out])),
            "言い直した文の割合": float(np.mean([rt == "言い直し" for _, rt in out])),
            "捨てた候補（1返事あたり）": drop / n,
            "平均の長さ": float(np.mean([len(s) for s, _ in out])),
        }
        print(name, res[name], flush=True)
    human = [utts[r[3]] for r in rows]
    res["人の返事"] = {"崩れた文の割合": float(np.mean([broken(s) for s in human]))}
    print("人の返事", res["人の返事"])
    order = np.random.default_rng(9)
    lines, key, k = ["番号\t相手の発言\t返事"], ["番号\t出どころ"], 0
    for i, r in enumerate(rows[:60]):
        opts = [("耳なし", brain.text(outs["耳なし"][i][0])), ("耳あり", brain.text(outs["耳あり"][i][0]))]
        for j in order.permutation(2):
            lines.append(f"{k}\t{brain.text(utts[r[0]])}\t{opts[j][1]}")
            key.append(f"{k}\t{opts[j][0]}")
            k += 1
    (ROOT / "results" / "v3_ear_blind.tsv").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "results" / "v3_ear_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")
    res["例"] = [{"相手": brain.text(utts[r[0]]), "耳なし": brain.text(outs["耳なし"][i][0]),
                 "耳あり": brain.text(outs["耳あり"][i][0]), "出どころ": outs["耳あり"][i][1]}
                for i, r in enumerate(rows[:30])]
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("保存:", OUT)


if __name__ == "__main__":
    main()
