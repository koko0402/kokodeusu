"""実験E14：最終の設定の脳（欲求・気になる・話す準備つき）で5日間暮らす。

P2 の days.py と同じ5日分の出来事（data/days.txt）を使い、毎日
  朝   その日の出来事を3つ聞く（予想外の組があれば気になる印がつく）
  昼   ひとりで考える（さみしさが 0 → 1 に増え、さみしいと話しかける）
  夜   眠る（海馬の再生で皮質へ移す）。海馬の記憶は一晩で半分に薄れる
  翌朝 それまでの全部の日の出来事を思い出す
をくり返す。days.py との違いは、Agent（drives・話しかけ・H12・H15・H16）を通して暮らすこと。

    python experiments/e14_days_agent.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

import common as C
import p2_sleep as P
from days import load_days
from brain.core.agent import Agent
from brain.core.drives import DriveConfig
from brain.core.hippocampus import HippoConfig, MemoryBrain
from brain.core.thinker import ThinkerConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alone-s", type=float, default=40.0)
    ap.add_argument("--sleep-s", type=float, default=60.0)
    ap.add_argument("--hippo-keep", type=float, default=0.5)
    ap.add_argument("--downscale", action="store_true",
                    help="仮説 H18：眠ったあと、皮質の結合の合計を、暮らし始める前の合計に戻す（睡眠中のシナプスの縮小）")
    ap.add_argument("--fade", type=float, default=0.0,
                    help="仮説 H19：一晩で気になる印が薄れる時間 [秒]（0 で薄れない）")
    ap.add_argument("--wake-hippo-off", action="store_true",
                    help="切り分け用：ひとりで考えている間だけ、海馬から皮質・舞台への出力を止める")
    ap.add_argument("--reverse", action="store_true", help="切り分け用：5日分の出来事を逆の順で暮らす")
    ap.add_argument("--reset-a2", action="store_true",
                    help="仮説 H20：眠ると、考えの舞台の「飽き」（ゆっくりした後過分極）が抜ける")
    ap.add_argument("--no-learn", action="store_true", help="切り分け用：暮らしている間、皮質も海馬も何も学ばない")
    ap.add_argument("--sleep-lr", type=float, default=1.0, help="仮説 H21：眠っている間の皮質の学習の速さの倍率")
    ap.add_argument("--interleave", action="store_true",
                    help="仮説 H22：眠っている間、今日の出来事の再生と、皮質が昔の連想を再生する時間を交互にする")
    ap.add_argument("--habit-k", type=float, default=0.0, help="仮説 H23：考えた話題への、日をまたぐ慣れの強さ")
    ap.add_argument("--wake-ach", type=float, default=0.0,
                    help="仮説 H24：ひとりで考えている間のアセチルコリン（皮質の連想の信号を 1−この値 倍に弱める）")
    ap.add_argument("--habit-tau", type=float, default=120.0, help="H23 の慣れの時定数 [秒]（起きている時間で数える）")
    ap.add_argument("--soft-bound", type=float, default=0.0,
                    help="仮説 H29：暮らしている間の皮質の学習に、柔らかい上限（目標の強さ）をつける（0 で使わない）")
    ap.add_argument("--std-u", type=float, default=0.0,
                    help="仮説 H30：起きている間の皮質の連想の結合の短期抑圧（1回の発火で使う伝達物質の割合、0 で使わない）")
    ap.add_argument("--std-tau", type=float, default=2000.0, help="H30 の伝達物質が回復する時定数 [ms]")
    ap.add_argument("--std-exempt-body", action="store_true", help="H30 の抑圧を、体の状態の言葉の集団にはかけない")
    ap.add_argument("--pair-u", type=float, default=0.0,
                    help="仮説 H31：一緒に燃えている概念どうしの結合だけが疲れる強さ（0 で使わない）")
    ap.add_argument("--pair-tau", type=float, default=5000.0, help="H31 の回復の時定数 [ms]")
    ap.add_argument("--save-w", action="store_true", help="5日後の概念どうしの結合の強さを保存する（分析用）")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t_start = time.perf_counter()
    base = C.load_episodes(C.ROOT / "data" / "experiences_plus.txt")
    days = load_days(C.ROOT / "data" / "days.txt")
    order = list(range(len(days)))[::-1] if a.reverse else list(range(len(days)))
    concepts = sorted({w for e in base for w in e} | {w for d in days for e in d for w in e})
    cache = C.ROOT / "results" / f"e14_base_seed{a.seed}.pkl"
    if cache.exists():
        br = pickle.loads(cache.read_bytes())
    else:
        br = MemoryBrain(concepts, ThinkerConfig(seed=a.seed, w_cg=1.5), HippoConfig(gate_sleep=True))
        rng = np.random.default_rng(a.seed)
        br.hippo = False
        for _ in range(3):   # これまでの人生（経験ファイル＋さみしい・知りたい出来事）を3周
            for i in rng.permutation(len(base)):
                br.experience(base[i])
        br.hippo = True
        cache.write_bytes(pickle.dumps(br))
    br.assoc.lr = br.cfg.lr * P.CORTEX_SLOW   # days.py と同じく、起きて聞いたときの皮質の学習はゆっくり
    br.seen = np.zeros(br.m, dtype=np.float32)
    for e in base:
        for w in e:
            br.seen[br.index[w]] += 3
    br.novelty[:] = 0
    print(f"これまでの人生を学習: {time.perf_counter() - t_start:.0f}秒", flush=True)
    ag = Agent(br, dcfg=DriveConfig(salience_mv=100.0, focus_one=True, insight_lr=0.5, need_priority=6.0),
               cortex_once=1.0, habit_k=a.habit_k,
               habit_tau_ms=a.habit_tau * 1000)
    w_total0 = float(br.assoc.w.sum())
    if a.soft_bound > 0:
        br.assoc.soft_bound = a.soft_bound
    from brain.core.agent import set_cortex_std
    set_cortex_std(br, a.std_u, a.std_tau, exempt_body=a.std_exempt_body)
    br.pair_u, br.pair_tau, br.pair_R = a.pair_u, a.pair_tau, None
    def concept_w():
        W = br.assoc.w
        M = np.add.reduceat(np.add.reduceat(W, np.arange(0, W.shape[0], br.cfg.k), axis=0),
                            np.arange(0, W.shape[1], br.cfg.k), axis=1)
        return M
    M0 = concept_w() if a.save_w else None
    base_recall = None
    if a.save_w:   # 比べるため：昔の出来事（経験ファイルから20個）を、暮らし始める前に皮質だけで思い出せる割合
        h = br.hippo
        br.hippo = False
        samp = [base[i] for i in np.random.default_rng(99).choice(len(base), 20, replace=False)]
        base_recall = {"cue1": P.recall_score(br, samp), "cue2": P.recall_score2(br, samp)}
        br.hippo = h
        print("昔の出来事の思い出し（皮質だけ）:", base_recall, flush=True)
    if a.no_learn:
        br.assoc.learning = False
        br.hproj.learning = False
    co, _ = C.context(br)
    lone = br.index["さみしい"]
    base_words = {w for e in base for w in e}
    seen, log = [], []
    for d, eps in enumerate([days[i] for i in order], start=1):
        found = []
        for ep in eps:
            found += ag.hear(ep)
        seen.append(eps)
        n0, tr0 = len(ag.log), len(ag.trace)
        al = int(a.alone_s * 1000)

        def body(t, b):
            b["さみしさ"] = min(1.0, t / al)
        if a.wake_hippo_off:
            br.hippo = False
        br.ach = a.wake_ach
        ag.live(al, body)
        br.ach = 0.0
        br.hippo = True
        says = ag.log[n0:]
        tr = ag.trace[tr0:]
        on_sets = [x["on"] for x in tr]
        aloud = [s for s in says if s.aloud]
        new_words = {w for e in eps for w in e} - base_words
        inner = [w for s in says for w in s.words]
        lonely = [s for s in aloud if s.reason.startswith("さみしさ")]
        linked = [bool(co[lone, [br.index[w] for w in s.words if w != "さみしい"]].any()) or "さみしい" in s.words
                  for s in lonely]
        ag.hear(["友達", "話す", "嬉しい"], from_person=True)   # 夕方に話しかけてもらう（さみしさ → 0）
        ag.live(3000)
        lr = br.assoc.lr
        br.assoc.lr = lr * a.sleep_lr
        if a.interleave:
            cb, gg = br.c_bias, br.g_gain
            br.c_bias = br.g_gain = None
            br.sleep(int(a.sleep_s * 1000), interleave=True)
            br.c_bias, br.g_gain = cb, gg
            ag.dr.body["眠気"] = ag.dr.body["疲れ"] = 0.0
            ag.dr.apply()
            ag.clock += int(a.sleep_s * 1000)
        else:
            ag.sleep(int(a.sleep_s * 1000))
        br.assoc.lr = lr
        br.hproj.w *= a.hippo_keep
        a2_mean = float(br.G.a2.mean())
        if a.reset_a2:
            br.G.a2[:] = 0
        if a.fade > 0:
            ag.fade_salience(int(a.fade * 1000))
        q = [f"{x}→{y}" for x, y, _ in ag.dr.queue]
        if a.downscale:
            br.assoc.w *= np.float32(w_total0 / float(br.assoc.w.sum()))
        by_day = [P.recall_score(br, s) for s in seen]
        h = br.hippo
        br.hippo = False
        ctx = [P.recall_score(br, s) for s in seen]
        ctx2 = [P.recall_score2(br, s) for s in seen]   # 2語を手がかりにした思い出し（皮質だけ）
        br.hippo = h
        row = {"day": d, "surprise": [f"{x}→{y}" for x, y, _ in found], "recall_by_day": by_day, "cortex_by_day": ctx, "cortex2_by_day": ctx2,
               "inner_new_word_frac": float(np.mean([w in new_words for w in inner])) if inner else 0.0,
               "n_inner": sum(1 for s in says if not s.aloud), "aloud": [(s.t_ms, " ".join(s.words), s.reason) for s in aloud],
               "lonely_linked": float(np.mean(linked)) if linked else None,
               "unique_on": len({w for o in on_sets for w in o}), "mean_on": float(np.mean([len(o) for o in on_sets])),
               "silent_s": sum(1 for o in on_sets if not o), "on_per_s": on_sets, "queue_after_night": q,
               "stage_a2_mean_before_reset": a2_mean, "w_total": float(br.assoc.w.sum())}
        log.append(row)
        print(f"{d}日目  予想外: {'、'.join(row['surprise']) or 'なし'}  心の中のひと言 {row['n_inner']} 回、"
              f"今日の新しい言葉 {row['inner_new_word_frac']:.0%}、出てきた概念 {row['unique_on']} 種類、"
              f"舞台に何も燃えていない秒 {row['silent_s']}", flush=True)
        for t, w, r in row["aloud"]:
            print(f"    話しかける「{w}」 理由: {r}", flush=True)
        print("  翌朝の思い出し: " + " ".join(f"{i + 1}日目 {v:.0%}" for i, v in enumerate(by_day))
              + " / 皮質だけ: " + " ".join(f"{i + 1}日目 {v:.0%}" for i, v in enumerate(ctx)), flush=True)
    out = {"seed": a.seed, "days": log, "wall_s": time.perf_counter() - t_start}
    if a.save_w:
        M1 = concept_w()
        def pair_mean(M, eps_):
            v = [M[br.index[x], br.index[y]] for e in eps_ for x in e for y in e if x != y]
            return float(np.mean(v))
        out["base_recall_before"] = base_recall
        out["w_pairs"] = {"base_before": pair_mean(M0, base), "base_after": pair_mean(M1, base),
                          "days_after": [pair_mean(M1, days[i]) for i in order]}
        print("概念どうしの結合の平均（同じ出来事の中）:", out["w_pairs"], flush=True)
    (C.ROOT / "results" / f"e14_days_seed{a.seed}{a.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"計算 {out['wall_s']:.0f}秒")


if __name__ == "__main__":
    main()
