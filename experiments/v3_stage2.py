"""第3版・2段目：1段目の脳を、知らない相手と何日も話させて、自分で考えて動くかを見る。

相手は同じく1段目で育った脳だが、好きな話題（釣り／ピアノ／キャンプ）を持っていて、
その話をよくする。脳はそれを知らない。正解を教える先生はいない。

    OMP_NUM_THREADS=1 python experiments/v3_stage2.py   # 4条件 × 3相手、6日
    python experiments/v3_stage2.py --quick    # 2日だけ

条件：全部あり／欲求なし（好みを学ばない・自分から話しかけない）／
      学び直しなし（予想野を直さない）／夜なし
測るもの（どれも脳には教えていない）：
    相手の言葉の驚き（相手を分かってきたか）、驚いたあとに聞く割合と驚かないときに聞く割合、
    相手の好きな話題を自分から出す割合、自分から話しかけた回数、決まり文句の割合
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = ROOT / "results" / "v3_stage1.npz"
OUT = Path(os.environ.get("V3_STAGE2_OUT", ROOT / "results" / "v3_stage2.json"))

PERSONAS = {
    "釣り": ["釣り", "海", "魚", "船", "釣れ", "釣っ"],
    "ピアノ": ["ピアノ", "曲", "練習", "音楽", "弾い", "弾く"],
    "キャンプ": ["キャンプ", "テント", "山", "星"],
}
CONDS = {
    "全部あり": dict(drives=True, relearn=True, night=True),
    "欲求なし": dict(drives=False, relearn=True, night=True),
    "学び直しなし": dict(drives=True, relearn=False, night=False),
    "夜なし": dict(drives=True, relearn=True, night=False),
}


class Partner:
    """好きな話題を持つ相手。1段目の脳の重みを借り、予想に好きな話題を足して話す。"""

    def __init__(self, brain, words, rng, pW):
        self.b, self.rng = brain, rng
        self.ids = np.array([brain.voc.index[w] for w in words if w in brain.voc.index], np.int64)
        self.pW = pW                            # 相手自身の予想野（学ばない）

    def say(self, heard, mine=None, before=None):
        from brain.core.mimic import gist_from, softmax
        b = self.b
        a, r = b.pred.code(heard, mine, before)
        p = softmax(r @ self.pW[a] + b.pred.read.b) if len(a) else b.prior.copy()
        p[: b.voc.n_func] = 0
        p /= p.sum()
        p[self.ids] += 0.08 * self.rng.random(len(self.ids))   # 好きな話題がいつも頭の片隅にある
        p /= p.sum()
        gi, gw = gist_from(p)
        cands = []
        for _ in range(3):
            s = b.speak.say(gi, gw, heard, self.rng)
            if s:
                cands.append(np.array(s, np.int64))
        for rid, _ in b.mem.recall(a, top=5) if len(a) else []:
            cands.append(b.utts[rid])
        if not cands:
            return [], p
        sc = [b.score(p, (gi, gw), heard, s) for s in cands]
        return list(cands[int(np.argmax(sc))]), p


def is_question(text: str) -> bool:
    return "？" in text or "?" in text or text.endswith("か")


def run(args):
    cond, persona, seed, days, turns, convs, lr = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    import copy
    from brain.core.selfmind import SelfMind
    rng = np.random.default_rng(seed)
    brain = copy.copy(BASE)                      # 育った脳を写す（重い部分は共有し、変わる所だけ別にする）
    brain.pred = copy.copy(BASE.pred)
    brain.pred.read = copy.copy(BASE.pred.read)
    brain.pred.read.W = BASE.pred.read.W.copy()
    brain.pred.read.b = BASE.pred.read.b.copy()
    brain.pred.read._t = None if BASE.pred.read._t is None else BASE.pred.read._t
    if brain.pred.read._t is not None:
        brain.pred.read._W = brain.pred.read._t.from_numpy(brain.pred.read.W)
        brain.pred.read._b = brain.pred.read._t.from_numpy(brain.pred.read.b)
    brain.mem = copy.copy(BASE.mem)
    brain.mem.cells = list(BASE.mem.cells)
    brain.mem.reply = list(BASE.mem.reply)
    brain.utts = list(BASE.utts)
    pW = BASE.pred.read.W                        # 相手の予想野は元のまま（学ばない）
    me = SelfMind(brain, rng, lr_online=lr, **CONDS[cond])
    pa = Partner(brain, PERSONAS[persona], np.random.default_rng(seed + 100), pW)
    pset = set(pa.ids.tolist())
    others = np.array([brain.voc.index[w] for k, ws in PERSONAS.items() if k != persona for w in ws
                       if w in brain.voc.index], np.int64)
    log = []
    hint = None
    for day in range(days):
        rec = {"日": day + 1, "驚き": [], "聞く_驚いた後": [], "聞く_ふだん": [], "相手の話題": [],
               "話しかけ": 0, "相手から": 0, "話しかけの話題": [], "決まり文句": [], "例": []}
        for cv in range(convs):
            # 黙っている時間：さみしさがたまったら自分から話しかける
            opened = False
            for _ in range(4):
                if me.tick_silence():
                    opened = True
                    break
            if opened:
                mine = me.open_talk(hint)
                rec["話しかけ"] += 1
                text = brain.text(mine)
                rec["例"].append(("脳から", text))
                rec["話しかけの話題"].append(bool(set(mine) & pset))
                pheard, _ = pa.say(np.array(mine, np.int64))
            else:
                rec["相手から"] += 1
                pheard, _ = pa.say(np.zeros(0, np.int64))
                mine = None
            heard = np.array(pheard, np.int64)
            context = (np.array(mine, np.int64), None, None) if mine is not None else None
            before = None
            for t in range(turns):
                info = me.hear(heard, context, engaged=_engaged(mine, heard, brain))
                rec["驚き"].append(info["驚き"])
                out, _ = me.speak(heard, None if mine is None else np.array(mine, np.int64), before)
                text = brain.text(out)
                q = is_question(text)
                (rec["聞く_驚いた後"] if info["驚き"] > np.median(rec["驚き"]) else rec["聞く_ふだん"]).append(q)
                rec["相手の話題"].append(bool(set(out) & pset))
                rec["決まり文句"].append(len(brain.voc.content(np.array(out, np.int64))) == 0)
                if len(rec["例"]) < 14:
                    rec["例"].append(("相手", brain.text(heard)))
                    rec["例"].append(("脳", text))
                before, mine = heard, out
                context = (heard, np.array(mine, np.int64), before)
                pheard, _ = pa.say(np.array(out, np.int64), heard, None)
                heard = np.array(pheard, np.int64)
                if info["驚き"] > 0.5:
                    hint = heard
        me.night()
        rec["相手の話題の予想"] = probe(brain, me, pa.ids, others)
        print(f"  {cond} {persona} {day + 1}日目 おわり", flush=True)
        log.append({k: (float(np.mean(v)) if isinstance(v, list) and v and not isinstance(v[0], tuple) else v)
                    for k, v in rec.items()})
    return {"条件": cond, "相手": persona, "日ごと": log}


PROBE = ["こんにちは！", "最近どうですか？", "休みの日は何をしていますか？", "昨日は何をしましたか？",
         "好きなことは何ですか？", "最近楽しかったことはありますか？", "週末の予定はありますか？",
         "はい、そうなんです。"]


def probe(brain, me, own, others) -> float:
    """相手と話す場面を思い浮かべたとき、相手の好きな話題をほかの話題より何倍予想するか。"""
    a = b = 0.0
    for s in PROBE:
        p = brain.pred.predict(np.zeros(0, np.int64), brain.tokens(s), None)
        a += p[own].mean()
        b += p[others].mean()
    return float(a / (b + 1e-12))


def _engaged(mine, heard, brain) -> float:
    if mine is None:
        return 0.2
    a = set(brain.voc.content(np.array(mine, np.int64)).tolist())
    b = set(brain.voc.content(heard).tolist())
    return float(min(1.0, 0.3 + (len(a & b) / max(1, len(a)))))


BASE = None


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--days", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.15, help="会話の中で予想野を直す強さ")
    a = ap.parse_args()
    days = 2 if a.quick else a.days
    jobs = [(c, p, i, days, 8, 3, a.lr) for c in CONDS for i, p in enumerate(PERSONAS)]
    if a.quick:
        jobs = jobs[:1]
    from brain.core.mimic import MimicBrain
    BASE = MimicBrain.load(MODEL)
    BASE.mem.build()                              # 索引は親で1回だけ作り、子は共有して使う
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res:
        d0, d1 = r["日ごと"][0], r["日ごと"][-1]
        print(f'{r["条件"]:6} {r["相手"]:4} 驚き {d0["驚き"]:.2f}→{d1["驚き"]:.2f} '
              f'聞く(驚いた後/ふだん) {d1["聞く_驚いた後"]:.2f}/{d1["聞く_ふだん"]:.2f} '
              f'相手の話題 {d0["相手の話題"]:.2f}→{d1["相手の話題"]:.2f} 話しかけ {d1["話しかけ"]}')
    print("保存:", OUT)


if __name__ == "__main__":
    main()
