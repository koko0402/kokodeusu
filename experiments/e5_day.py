"""実験E5：ひとりで1日を過ごす統合デモ（感じる・気になる・話しかける・眠る）。

朝に出来事を聞く（1つは予想外）→ ひとりで考える（さみしさが少しずつ増える）→
人に話しかけてもらう → また考える（だんだん眠くなる）→ 眠る → 翌朝に思い出す。

記録するもの
  ・心の中のひと言と、外に向けて話した言葉、その理由（内部状態）  要求 R2
  ・自分の状態の言葉（「さみしい」「眠い」）が考えに出るか、状態の量とどれだけ合うか  要求 R10
  ・予想外だった出来事を考え直したか、翌朝に思い出せるか  要求 R3・H9

    python experiments/e5_day.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common as C
from brain.core.agent import make_agent

MORNING = [["朝", "鳥", "歌う", "気持ちいい"], ["猫", "泳ぐ", "海"], ["学校", "実験", "成功", "嬉しい"]]
PERSON = ["友達", "話す", "嬉しい"]


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alone1", type=float, default=60.0)
    ap.add_argument("--alone2", type=float, default=50.0)
    ap.add_argument("--sleep", type=float, default=40.0)
    ap.add_argument("--awake-lr", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--insight-lr", type=float, default=0.5, help="0 で「わかった瞬間の学習」を切る")
    ap.add_argument("--cortex-once", type=float, default=1.0, help="起きて聞いたときの皮質の学習の倍率（H14）")
    ap.add_argument("--sal-mv", type=float, default=100.0, help="気になる印の皮質への入力 [mV]（0 で気になる印を切る、診断用）")
    ap.add_argument("--need-priority", type=float, default=0.0, help="仮説 H15：欲求が強いと気になる印を弱める指数")
    ap.add_argument("--intent-mv", type=float, default=0.0, help="仮説 H16：話す前に、言いたいこと（さみしい）を押す強さ [mV]")
    ap.add_argument("--spoken-drop", type=float, default=0.0, help="仮説 H17：口に出した言葉の舞台の利得を下げる量（0〜1）")
    ap.add_argument("--std-u", type=float, default=0.0, help="仮説 H30：起きている間の皮質の連想の結合の短期抑圧（既定は使わない）")
    ap.add_argument("--std-tau", type=float, default=2000.0, help="H30 の回復の時定数 [ms]")
    ap.add_argument("--std-all", action="store_true", help="H30 の抑圧を、体の状態の言葉の集団にもかける")
    ap.add_argument("--lang", action="store_true", help="仮説 H25・H26：口に出す言葉を、言葉の順番の回路で文にする")
    a = ap.parse_args()
    t_start = time.perf_counter()
    d = np.load(C.assoc_file(a.seed))
    from brain.core.drives import DriveConfig
    ag = make_agent(list(d["concepts"]), d["w"], seed=a.seed, awake_lr=a.awake_lr,
                    dcfg=DriveConfig(salience_mv=a.sal_mv, salience_gain=1.0 if a.sal_mv > 0 else 0.0, focus_one=True,
                                     insight_lr=a.insight_lr, need_priority=a.need_priority),
                    cortex_once=a.cortex_once, intent_mv=a.intent_mv,
                    spoken_drop=a.spoken_drop, std_u=a.std_u)
    from brain.core.agent import set_cortex_std
    set_cortex_std(ag.brain, a.std_u, a.std_tau, exempt_body=not a.std_all)
    br = ag.brain
    if a.lang:
        from brain.core.language import make_language
        ag.lang = make_language(extra_words=br.concepts, seed=a.seed)
    import os
    for k, v in json.loads(os.environ.get("KOKO_CFG", "{}")).items():   # 実験E8：舞台のかたまりを小さくした脳
        setattr(br.cfg, k, v)
    diary = []

    def note(s):
        diary.append(s)
        print(s, flush=True)

    note(f"== 朝（個体 {a.seed}）")
    for ep in MORNING:
        found = ag.hear(ep)
        note(f"  聞いた「{' '.join(ep)}」" + (f" → 予想外: " + "、".join(f"{x}→{y}({s:.2f})" for x, y, s in found) if found else ""))

    n_before = len(ag.log)
    a1 = int(a.alone1 * 1000)

    def body1(t, b):   # ひとりでいると、さみしさが 0 → 1 に増える
        b["さみしさ"] = min(1.0, t / a1)
    ag.live(a1, body1)
    note("== ひとりで考える（さみしさが増えていく）")
    for s in ag.log[n_before:]:
        if s.aloud:
            note(f"  {s.t_ms / 1000:6.1f}秒 話しかける「{s.sentence or ' '.join(s.words)}」 理由: {s.reason}")
    note(f"  心の中のひと言 {sum(1 for s in ag.log[n_before:] if not s.aloud)} 回、話しかけ {sum(1 for s in ag.log[n_before:] if s.aloud)} 回")

    ag.hear(PERSON, from_person=True)
    note(f"== 人に話しかけてもらう「{' '.join(PERSON)}」（さみしさ → 0）")
    n_mid = len(ag.log)
    a2 = int(a.alone2 * 1000)

    def body2(t, b):   # さみしさはゆっくり戻り、だんだん眠く・疲れてくる
        b["さみしさ"] = min(1.0, 0.5 * t / a2)
        b["眠気"] = min(1.0, max(0.0, (t - 0.3 * a2) / (0.7 * a2)))
        b["疲れ"] = 0.5 * b["眠気"]
    ag.live(a2, body2)
    note("== 夕方（だんだん眠くなる）")
    for s in ag.log[n_mid:]:
        if s.aloud:
            note(f"  {s.t_ms / 1000:6.1f}秒 話しかける「{s.sentence or ' '.join(s.words)}」 理由: {s.reason}")
    last = [s for s in ag.log[n_mid:] if not s.aloud][-6:]
    for s in last:
        note(f"  {s.t_ms / 1000:6.1f}秒 （心の中）「{' '.join(s.words)}」 眠気 {s.state.get('眠気', 0):.2f}")

    if a.sleep > 0:
        note("== 眠る")
        rep = ag.sleep(int(a.sleep * 1000))
        top = np.argsort(-rep)[:8]
        note("  眠っている間に海馬がよく再生した概念: " + "、".join(br.concepts[i] for i in top))
    else:
        note("== 眠らない（対照）")

    note("== 翌朝：思い出す（海馬の記憶を半分に薄めてから）")
    br.hproj.w *= 0.5
    br.c_bias = br.g_gain = None   # 思い出しテストの間は、欲求や気になる印の入力を止める（条件をそろえる）
    recall = {}
    for ep in MORNING:
        act = br.recall(ep[:2] if ep[0] == "朝" else ep[0], ach=0.7)
        cues = ep[:2] if ep[0] == "朝" else ep[:1]
        rest = [w for w in ep if w not in cues]
        for w in cues:
            act[br.index[w]] = -1
        order = list(np.argsort(-act))
        ranks = {w: order.index(br.index[w]) + 1 for w in rest}
        recall[" ".join(ep)] = ranks
        note(f"  手がかり「{' '.join(cues)}」→ 残りの語の順位 " + "、".join(f"{w}:{r}位" for w, r in ranks.items()))

    # 海馬を消して皮質だけで思い出す（眠って皮質へ移った分だけが残る）
    br.forget_hippocampus()
    note("== 海馬を消して、皮質だけで思い出す")
    recall_ctx = {}
    for ep in MORNING:
        cues = ep[:2] if ep[0] == "朝" else ep[:1]
        act = br.recall(cues if len(cues) > 1 else cues[0], ach=0.7)
        rest = [w for w in ep if w not in cues]
        for w in cues:
            act[br.index[w]] = -1
        order = list(np.argsort(-act))
        recall_ctx[" ".join(ep)] = {w: order.index(br.index[w]) + 1 for w in rest}
        note(f"  手がかり「{' '.join(cues)}」→ " + "、".join(f"{w}:{r}位" for w, r in recall_ctx[' '.join(ep)].items()))

    # 要求 R10：自分の状態の言葉が、状態の量に合わせて考えに出るか
    tr = ag.trace
    r10 = {}
    for state, word in [("さみしさ", "さみしい"), ("眠気", "眠い")]:
        lv = [x[state] for x in tr]
        on = [word in x["on"] for x in tr]
        r10[word] = {"corr": corr(lv, on), "on_when_high": float(np.mean([o for l, o in zip(lv, on) if l >= 0.6] or [0])),
                     "on_when_low": float(np.mean([o for l, o in zip(lv, on) if l < 0.2] or [0]))}
        note(f"  状態「{state}」と考えの中の「{word}」: 相関 {r10[word]['corr']:.2f}、"
             f"状態が高いとき {r10[word]['on_when_high']:.0%} / 低いとき {r10[word]['on_when_low']:.0%} の秒で舞台に出た")
    aloud = [s for s in ag.log if s.aloud]
    # 要求 R2：外に話した言葉が、理由の状態と中身でつながっているか
    co, _ = C.context(br)
    lone = br.index["さみしい"]
    linked = []
    for s in aloud:
        if s.reason.startswith("さみしさ"):
            ids = [br.index[w] for w in s.words]
            linked.append(lone in ids or bool(co[lone, ids].any()))
    r2 = float(np.mean(linked)) if linked else None
    note(f"  話しかけ {len(aloud)} 回。さみしさが理由の話しかけのうち、中身が「さみしい」とつながっていた割合: "
         + (f"{r2:.0%}" if r2 is not None else "なし"))
    explains = []
    if a.lang:
        note("== 「どうして？」と聞かれたら")
        for s in aloud:
            e = ag.explain(s)
            if e:
                explains.append({"said": s.sentence, "reason": s.reason, "explain": e})
                note(f"  「{s.sentence}」 → どうして？ → 「{e}」")
    out = {"seed": a.seed, "diary": diary, "explains": explains, "recall": recall, "recall_cortex": recall_ctx, "r10": r10, "r2_linked": r2,
           "utterances": [{"t": s.t_ms, "words": s.words, "aloud": s.aloud, "reason": s.reason, "sentence": s.sentence,
                           "state": s.state} for s in ag.log],
           "trace": tr, "wall_s": time.perf_counter() - t_start}
    (C.ROOT / "results" / f"e5_day_seed{a.seed}{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"計算 {out['wall_s']:.0f}秒")


if __name__ == "__main__":
    main()
