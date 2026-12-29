"""会話で聞いた出来事を覚えて、あとで「誰に？」「何を？」に答えられるか（実際の雑談で）。

    python experiments/v9_events_talk.py --n 40

試験用の会話（学習に使っていない RealPersonaChat の会話）を1本ずつ、出来事の記憶
（brain/core/events.py, 1ミリ秒刻みの LIF＋STDP）に1回だけ聞かせる。会話ごとに新しい記憶を使う。
そのあと、聞いた文から「〇〇に」「〇〇を」のように役の違う2つを隠し、片方の役だけを聞く。
  例：「昨日、娘に自転車を買いました」を聞いたあと、「昨日、買いました」＋「に」→ 娘、＋「を」→ 自転車
隠した2語はどちらも同じ文の語なので、語の集まりとしてしか覚えていなければ、どちらが「に」でどちらが
「を」かを区別できず、半分しか当たらない。同じ会話のほかの文も覚えているので、その混ざりも起きる。

比べるもの
  - 結びつきあり：語と直後のつなぎの語の組を細胞で受ける（第4版と同じ考え）
  - 言葉の集まり：つなぎの語を無視する（第3版までの見方）
  - 語の重なりの上限：いちばん語が重なる文を正しく思い出せたとして、残りの中身の語からでたらめに選んだときの当たり

中身の語とつなぎの語の区別は、第4版と同じく出てくる回数（上位120語がつなぎの語）だけで決める。
どの助詞を隠すかは試験を作るためだけに使い、脳には教えない。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
ASK = ("が", "を", "に", "で", "と", "へ", "から")
N_FUNC = 120
COND = {"結びつきあり": {}, "語順なし": {"order": False}, "言葉の集まり": {"binding": False}, "学習なし": {"stdp": False}}
STOP = {"<pad>", "<?>", "<始>", "<終>"}


def sentences(words, utt):
    """発言を「。！？」で文に分け、語の列にする（不明な語は捨てる）。"""
    out, cur = [], []
    for i in utt:
        w = words[i]
        if w in STOP:
            continue
        cur.append(w)
        if w in ("。", "！", "？", "!", "?"):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def questions(sent, func):
    """隠せる（中身の語, その直後のつなぎの語）の位置。"""
    return [t for t in range(len(sent) - 1) if sent[t] not in func and sent[t + 1] in ASK and sent[t + 1] in func]


def run_dialogue(args):
    from brain.core.events import EventMemory
    sents, func_all, seed = args
    func = sorted({w for s in sents for w in s if w in func_all})
    content = sorted({w for s in sents for w in s if w not in func_all})
    if len(func) < 2 or len(content) < 4:
        return []
    qs = []
    for k, s in enumerate(sents):
        pos = questions(s, func_all)
        pairs = [(i, j) for i in pos for j in pos if i < j and s[i] != s[j] and s[i + 1] != s[j + 1]
                 and s[i] not in s[j + 2:] and s[j] not in s[:i]]
        if pairs:
            i, j = pairs[int(np.random.default_rng(seed + k).integers(len(pairs)))]
            qs.append((k, i, j, 0))
            qs.append((k, i, j, 1))
    if not qs:
        return []
    out = []
    for name, kw in COND.items():
        m = EventMemory(content, func, seed=seed, **kw)
        for s in sents:
            m.listen(s)
        for k, i, j, which in qs:
            s = sents[k]
            t = (i, j)[which]
            ans, p = s[t], s[t + 1]
            cue = [w for q, w in enumerate(s) if q not in (i, i + 1, j, j + 1)]
            got, _ = m.ask(cue, p)
            others = {w for w in s if w not in func_all and w not in cue}
            out.append({"cond": name, "ok": got == ans, "same_sent": got in others and got != ans,
                        "chance_bag": 1.0 / max(len(others), 1), "n_vocab": len(content),
                        "q": " ".join(cue), "p": p, "ans": ans, "got": got})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max_sent", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="v9_events_talk.json")
    a = ap.parse_args()
    from experiments.v3_stage1 import load_corpus
    words, utts, dlg, test = load_corpus()
    func_all = set(words[:N_FUNC])
    tds = np.where(test)[0][: a.n]
    jobs = []
    for d in tds:
        idx = np.where(dlg == d)[0]
        sents = [s for i in idx for s in sentences(words, utts[i]) if len(s) >= 3][: a.max_sent]
        jobs.append((sents, func_all, int(d)))
    t = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [r for rs in ex.map(run_dialogue, jobs) for r in rs]
    print(f"{time.time() - t:.0f}秒", flush=True)
    summ = {}
    for c in COND:
        rs = [r for r in res if r["cond"] == c]
        summ[c] = {"問題": len(rs), "正解": float(np.mean([r["ok"] for r in rs])),
                   "同じ文のほかの語を答えた": float(np.mean([r["same_sent"] for r in rs]))}
    rs = [r for r in res if r["cond"] == "結びつきあり"]
    summ["語の重なりの上限"] = float(np.mean([r["chance_bag"] for r in rs]))
    summ["でたらめ（その会話の中身の語から）"] = float(np.mean([1 / r["n_vocab"] for r in rs]))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    (R / a.out).write_text(json.dumps({"まとめ": summ, "例": res[:60]}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
