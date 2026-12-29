"""機嫌が言葉選びに効くか。

    python experiments/v4_mood.py      # → results/v4_mood.json（v3_stage1.npz と v4_flow.npz が必要）

1. 教えていない言葉にも、正しい向きの快・不快がついたか（快い言葉20・不快な言葉22で確かめる）
2. 効きの強さをどこまで上げてよいか：調整用の会話で10択の成績が落ちない範囲を見る
3. 同じ話しかけに、機嫌だけを変えて返事をさせ、返事の快・不快と、話への合い方がどう変わるか
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.flowbrain import FlowBrain  # noqa: E402
from brain.core.mood import SEEDS, Mood  # noqa: E402
from experiments.v3_stage1 import ctx, load_corpus  # noqa: E402
from experiments.v4_eval import scenes  # noqa: E402
from experiments.v4_train import split  # noqa: E402

POS = "嬉しく 楽しみ 笑顔 癒さ 感動 綺麗 ワクワク 満足 おいしい 快適 優しい 平和 喜ん 褒め 成功 元気 素晴らしい 楽しかっ 良かっ 楽しく".split()
NEG = "悲し 辛く 怖く 苦しい 失敗 病気 事故 怪我 ストレス 心配 大変 怒ら 泣い 面倒 ショック 後悔 死ん 残念 憂鬱 痛く 嫌 困っ".split()


def grow_mood(words, utts, dlg, test, **kw) -> Mood:
    m = Mood(words, **kw)
    m.condition([u for u, d in zip(utts, dlg) if not test[d]])
    return m


def main(n=150):
    words, utts, dlg, test = load_corpus()
    P, Va, T = split(utts, dlg, test)
    mood = grow_mood(words, utts, dlg, test)
    val = lambda ws: [float(mood.v[mood.index[w]]) for w in ws if w in mood.index]  # noqa: E731
    p, q = val(POS), val(NEG)
    res = {"教えていない言葉の向き(AUC)": float(np.mean([[a > b for b in q] for a in p])),
           "確かめた語数": [len(p), len(q)], "生まれつきの言葉": SEEDS}
    print(res["教えていない言葉の向き(AUC)"], len(p), len(q))
    brain = FlowBrain.load(ROOT / "results" / "v3_stage1.npz", ROOT / "results" / "v4_flow.npz", mood)
    fired = brain.cells.hear(utts)
    brain.remember(utts, P[:, 3], fired=fired)
    f = brain.field

    # 2) 効きの強さ
    rows, C = scenes(Va, 3000)
    h = f.context(fired, rows)[0]
    y = f.reply(fired, C.ravel())[0].view(len(rows), 10, -1)
    near = (y @ h[:, :, None])[:, :, 0].numpy()
    feel = np.array([mood.feel(utts[i]) for i in C.ravel()]).reshape(C.shape)
    m = np.zeros(len(rows))
    for i, r in enumerate(rows):
        mood.m = 0.0
        for g in (2, 1, 0):
            if r[g] >= 0:
                mood.hear(utts[r[g]])
        m[i] = mood.m
    res["効きの強さと10択"] = {str(w): float(((near + w * m[:, None] * feel).argmax(1) == 0).mean())
                       for w in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)}
    print(res["効きの強さと10択"])

    # 3) 機嫌だけを変えて同じ話しかけに答える
    rows = T[np.random.default_rng(11).choice(len(T), n, replace=False)]
    out = {}
    for only in ("思い出し", "組み立て"):
        for mm in (-0.8, 0.0, 0.8):        # 0.0 は機嫌の回路がない場合（第3版まで）と同じ
            rec = []
            for i, r in enumerate(rows):
                mood.m = mm
                c = ctx(utts, r)
                s, _, _ = brain.reply(*c, rng=np.random.default_rng(i), only=only)
                rec.append((mood.feel(s), float(brain.match(brain.think(*c), [s])[0]), brain.b.text(s)))
            o = out[f"{only}|{mm}"] = {"返事の快・不快": [x[0] for x in rec],
                                       "話への合い方": float(np.mean([x[1] for x in rec])), "返事": [x[2] for x in rec]}
            print(only, mm, round(float(np.mean(o["返事の快・不快"])), 3), round(o["話への合い方"], 3), flush=True)
    res["機嫌を変えた返事"] = out
    res["話しかけ"] = [brain.b.text(utts[r[0]]) for r in rows]
    (ROOT / "results" / "v4_mood.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
