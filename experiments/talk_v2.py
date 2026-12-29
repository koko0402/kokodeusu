"""会話野 第2版：言葉の枠・会話の記憶・気分つきで育て、会話として成り立つかを測る。

  python experiments/talk_v2.py               # 3条件（枠なしは1個体、ほかは2個体。並べて計算、約30分）

条件
  全部あり           {場所} などの枠あり、直前の自分の言葉あり
  枠なし             言葉をそのまま覚える（会話の練習に出てきた7割の言葉だけで練習）
  直前の言葉なし     前のターンに自分が何を言ったかを使わない

測るもの（すべて、学習に使わなかった言い方。枠の言葉は会話の練習に一度も出していない残り3割）
  初めての言い方   ふつうの文字で打った文を区切るところから全部通して、返事が手本と同じか
  噛み合い         返事にいちばん近い手本の返事が、その場面のものか
  崩れなし         手本に出てくる並びだけでできていて、ちゃんと言い終わる
  相手の言葉を使う 枠のある場面で、相手が言った言葉（初めて聞く言葉）を正しく返事に入れられたか
  続きの会話       台本（data/talk/test_dialogues.txt）の全ターンのうち、手本どおりに返せたターン
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from brain.core.conversation import Conversation  # noqa: E402
from brain.core.talk import END, Lexicon, TalkArea, detok, is_slot, load_scenes, load_slots  # noqa: E402

CORPUS = [os.path.join(ROOT, "data/talk/nichijou.txt"), os.path.join(ROOT, "data/talk/kaiwa.txt")]
SLOTS = os.path.join(ROOT, "data/talk/slots.tsv")
DIALOGUES = os.path.join(ROOT, "data/talk/test_dialogues.txt")
CONDS = {
    "全部あり": dict(slot=True, ctx=True),
    "枠なし": dict(slot=False, ctx=True),
    "直前の言葉なし": dict(slot=True, ctx=False),
}


def split_slots(slots: dict[str, list[str]]) -> tuple[dict, dict]:
    tr = {k: v[: int(len(v) * 0.7)] for k, v in slots.items()}
    te = {k: v[int(len(v) * 0.7):] for k, v in slots.items()}
    return tr, te


def fill(words: list[str], pick: dict[str, str]) -> list[str]:
    return [pick.get(w, w) if is_slot(w) else w for w in words]


def build(slot: bool = True, hold_out: bool = True):
    scenes = load_scenes(CORPUS, hold_out=hold_out)
    slots = load_slots(SLOTS)
    words = [w for s in scenes for x in s.inputs + s.test + s.replies + s.ctxs for w in x]
    allw = [w for v in slots.values() for w in v]
    if slot:
        lex = Lexicon(words, extra=allw)
    else:
        tr, _ = split_slots(slots)
        lex = Lexicon([w for w in words if not is_slot(w)] + [w for v in tr.values() for w in v] + ["それ", "君"],
                      extra=allw)
    return scenes, slots, lex


def training_data(scenes, slots, slot: bool, rng) -> list[tuple]:
    """1日ぶんの練習。気分はでたらめに選び、言い方が2つ以上ある場面は気分に合う言い方を手本にする。
    前の自分の言葉と関係のない話をされたときの練習も混ぜる（話題が変わっても返せるように）。
    枠なしのときは、枠に練習用の言葉を入れた文で練習する。"""
    tr, _ = split_slots(slots)
    data = []
    # 話題が変わるときの練習：前の自分の言葉が、いまの相手のひと言と関係ない場合。
    # 続きの場面の手がかりになっている言葉（@ に書いたもの）は使わない
    used = {tuple(c) for s in scenes for c in s.ctxs}
    other = [r for s in scenes for r in s.replies if tuple(r) not in used]
    for s in scenes:
        if not s.ctxs:
            for x in s.inputs:
                k = int(rng.integers(3))
                c = other[int(rng.integers(len(other)))]
                y = s.reply_for(k)
                if slot:
                    data.append((x, c, y, k))
                else:
                    pick = {cc: str(rng.choice(v)) for cc, v in tr.items()}
                    pick["{あなた}"], pick["{好き}"] = "君", "それ"
                    data.append((fill(x, pick), fill(c, pick), fill(y, pick), k))
        for x in s.inputs:
            # 言い方が気分で分かれる場面は、気分ごとに1回ずつ。分かれない場面は、でたらめな気分で1回
            moods = range(3) if len(s.replies) > 1 else [int(rng.integers(3))]
            for k in moods:
                for ctx in s.ctxs or [[]]:
                    y = s.reply_for(k)
                    for _ in range(1 if slot else 2):
                        if slot:
                            data.append((x, ctx, y, k))
                        else:
                            pick = {c: str(rng.choice(v)) for c, v in tr.items()}
                            pick["{あなた}"], pick["{好き}"] = "君", "それ"
                            data.append((fill(x, pick), fill(ctx, pick), fill(y, pick), k))
    return data


def train(ta: TalkArea, scenes, slots, slot: bool, epochs: int, seed: int, log=None) -> None:
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        data = training_data(scenes, slots, slot, rng)
        idx = rng.permutation(len(data))
        lr = 0.5 if ep < epochs * 2 // 3 else 0.2
        acc = [ta.teach([data[j] for j in idx[k:k + 32]], lr=lr) for k in range(0, len(idx), 32)]
        if log:
            log(ep, float(np.mean(acc)))


def edit(a, b) -> int:
    d = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return int(d[-1])


def new_conv(ta, lex, slots, scenes, slot: bool, seed: int) -> Conversation:
    c = Conversation(ta, lex, slots if slot else {}, scenes, mind=None, seed=seed)
    return c


def score(ta, lex, scenes, slots, slot: bool, ctx_on: bool, seed: int) -> dict:
    """初めての言い方 × 会話で一度も聞いていない言葉で、文字から全部通して返事をさせる"""
    _, te = split_slots(slots)
    rng = np.random.default_rng(seed + 77)
    replies_slot = [r for s in scenes for r in s.replies]
    exact = intent = clean = use_ok = use_n = 0
    ex = []
    bigrams = set()
    for r in replies_slot:
        seq = ["<始>"] + r + [END]
        bigrams.update(zip(seq, seq[1:]))
    items = [s for s in scenes if s.test]
    for s in items:
        pick = {c: str(rng.choice(v)) for c, v in te.items()}
        k = int(rng.integers(3))
        conv = new_conv(ta, lex, slots, scenes, slot, seed)
        conv.mood = lambda k=k: k                                  # 気分を決めて試す
        conv.last = s.ctx if ctx_on else []
        if not slot:
            conv.last = [w for w in fill(s.ctx, pick) if w in lex.ix] if ctx_on else []
        for w in s.ctx:
            if is_slot(w) and w in pick:
                conv.topic[w] = pick[w]
        text = detok(fill(s.test[0], pick))
        gold = detok(fill(s.reply_for(k), {**pick, "{あなた}": "君", "{好き}": "まだ聞いてない"}))
        conv.user = {}
        got = conv.respond(text)
        exact += got == gold
        # 噛み合い：枠を戻した形で、いちばん近い手本の返事
        golds = [detok(fill(r, {**pick, "{あなた}": "君", "{好き}": "まだ聞いてない"})) for r in replies_slot]
        near = min(range(len(golds)), key=lambda j: edit(list(got), list(golds[j])))
        intent += replies_slot[near] in s.replies
        raw = conv.last
        seq = ["<始>"] + raw + [END]
        ok = all(bg in bigrams for bg in zip(seq, seq[1:])) if slot else True
        clean += ok
        slot_words = [pick[w] for w in s.reply_for(k) if is_slot(w) and w in pick]
        if slot_words:
            use_n += 1
            use_ok += all(w in got for w in slot_words)
        ex.append(dict(scene=s.name, ctx=detok(fill(s.ctx, pick)), said=text, reply=got, gold=gold, exact=got == gold))
    n = len(items)
    return dict(exact=exact / n, intent=intent / n, clean=clean / n, use=use_ok / max(use_n, 1), n=n, examples=ex)


def load_dialogues(path: str) -> list[list[tuple[str, str]]]:
    out, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            cur = []
            out.append(cur)
        elif line.startswith("> "):
            cur.append([line[2:].strip(), ""])
        elif line.startswith("< ") and cur:
            cur[-1][1] = line[2:].strip()
    return [[tuple(t) for t in d] for d in out]


def dialogue_score(ta, lex, scenes, slots, slot: bool, ctx_on: bool, seed: int) -> dict:
    ok = n = 0
    logs = []
    for d in load_dialogues(DIALOGUES):
        conv = new_conv(ta, lex, slots, scenes, slot, seed)
        conv.mood = lambda: 0
        log = []
        for said, gold in d:
            if not ctx_on:
                conv.last = []
            got = conv.respond(said)
            hit = got == gold.replace(" ", "")
            ok += hit
            n += 1
            log.append(dict(said=said, reply=got, gold=gold.replace(" ", ""), ok=hit))
        logs.append(log)
    return dict(turns=ok / n, n=n, logs=logs)


def run_one(args) -> dict:
    cond, seed, epochs, n_h = args
    c = CONDS[cond]
    scenes, slots, lex = build(c["slot"])
    ta = TalkArea(lex, seed=seed, n_h=n_h, use_ctx=c["ctx"])
    t0 = time.time()
    curve = []

    def log(ep, acc):
        curve.append(acc)
        print(f"  [{cond} 個体{seed}] {ep + 1}日目 練習で手本どおりの語 {acc:.3f} ({time.time() - t0:.0f}秒)", flush=True)

    train(ta, scenes, slots, c["slot"], epochs, seed, log)
    te = score(ta, lex, scenes, slots, c["slot"], c["ctx"], seed)
    dl = dialogue_score(ta, lex, scenes, slots, c["slot"], c["ctx"], seed)
    if cond == "全部あり" and seed == 0:
        np.savez_compressed(os.path.join(ROOT, "results/talk_v2_model.npz"), w_out=ta.w_out, b_out=ta.b_out,
                            h_mean=ta.h_mean)
    return dict(cond=cond, seed=seed, curve=curve, test=te, dialogue=dl, minutes=(time.time() - t0) / 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n_h", type=int, default=4000)
    ap.add_argument("--only", default="")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/talk_v2.json")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    conds = [a.only] if a.only else list(CONDS)
    # 枠なしは練習の文が多くて重いので1個体だけ
    jobs = [(c, s, a.epochs, a.n_h) for c in conds for s in range(1 if c == "枠なし" else a.seeds)]
    jobs.sort(key=lambda j: j[0] != "枠なし")                  # 重いものから始める
    scenes, slots, lex = build()
    print(f"場面 {len(scenes)}、口の言葉 {len(lex)} 語、練習の言い方 {sum(len(s.inputs) for s in scenes)}、"
          f"試験の言い方 {sum(len(s.test) for s in scenes)}、続きの会話の台本 {len(load_dialogues(DIALOGUES))} 本")
    with Pool(min(a.procs, len(jobs))) as p:
        res = p.map(run_one, jobs)
    for c in conds:
        rs = [r for r in res if r["cond"] == c]
        f = lambda k: np.mean([r["test"][k] for r in rs])  # noqa: E731
        print(f"{c:　<7} 手本どおり {f('exact'):.2f}  噛み合い {f('intent'):.2f}  崩れなし {f('clean'):.2f}  "
              f"相手の言葉を使う {f('use'):.2f}  続きの会話 {np.mean([r['dialogue']['turns'] for r in rs]):.2f}")
    json.dump(res, open(os.path.join(ROOT, a.out), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
