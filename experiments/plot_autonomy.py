"""E1〜E5 の結果を図と表（results/autonomy_summary.json）にまとめる。

    python experiments/plot_autonomy.py
"""

from __future__ import annotations

import json

import numpy as np

import common as C
import plotlib as P
from brain.core.drives import BODY_WORDS

R = C.ROOT / "results"
SEEDS = (0, 1, 2)


def load(pattern):
    out = []
    for s in SEEDS:
        f = R / pattern.format(s=s)
        if f.exists():
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def e1(summary):
    runs = load("e1_topics_seed{s}.json")
    if not runs:
        return
    conds = list(runs[0]["conds"])
    get = lambda k: [[r["conds"][c].get(k, 0) for r in runs] for c in conds]  # noqa: E731
    cv = P.Canvas(1300, 560, "E1 話題から話題への移り変わり（120秒×3個体、点は個体）")
    P.bars(cv, (20, 110, 760, 540), conds,
           {"直前の話題と関係あり": get("follow_topic"), "無作為な時刻の話題と": get("null_random_time"),
            "無作為な概念（出現回数をそろえる）": get("null_random_concept")}, ymax=1.0,
           subtitle="新しく燃えた概念が、直前の話題と一緒に経験したものか")
    P.bars(cv, (800, 110, 1280, 540), conds, {"同じ話題への逆戻り": get("repeat_rate")}, ymax=1.0,
           subtitle="直前5話題への逆戻り")
    cv.save(R / "fig_e1_topics.png")
    summary["E1"] = {c: {k: float(np.mean([r["conds"][c].get(k, 0) for r in runs]))
                         for k in ("follow_topic", "null_random_time", "null_random_concept", "repeat_rate",
                                   "unique_concepts", "entropy_bits", "topic_size", "topics_per_min")}
                     for c in conds}


def e2(summary):
    runs = load("e2_body_seed{s}.json")
    if not runs:
        return
    states = list(BODY_WORDS)
    def val(state, lv, key, target):
        out = []
        for r in runs:
            for row in r["runs"]:
                if row["state"] == state and abs(row["level"] - lv) < 1e-9:
                    out.append(row["shares"][target][key])
        return out
    groups = [BODY_WORDS[s] for s in states]
    ser_w = {"状態なし": [val("なし", 0.0, "word", s) for s in states],
             "状態0.5": [val(s, 0.5, "word", s) for s in states],
             "状態1.0": [val(s, 1.0, "word", s) for s in states]}
    ser_a = {"状態なし": [val("なし", 0.0, "assoc8", s) for s in states],
             "状態0.5": [val(s, 0.5, "assoc8", s) for s in states],
             "状態1.0": [val(s, 1.0, "assoc8", s) for s in states]}
    cv = P.Canvas(1300, 560, "E2 身体と気持ちの状態で、考える内容が変わるか（30秒×3個体）")
    P.bars(cv, (20, 110, 640, 540), groups, ser_w, ymax=0.7, subtitle="その状態の言葉が舞台で燃えていた時間")
    P.bars(cv, (670, 110, 1280, 540), groups, ser_a, ymax=0.7, subtitle="その言葉と連想の強い8概念が燃えていた割合")
    cv.save(R / "fig_e2_body.png")
    # 考えの中身から状態を当てる：状態の言葉の時間が、状態なしより最も増えた状態を答えにする
    acc = {}
    for lv in (0.5, 1.0):
        ok = []
        for r in runs:
            base = next(row for row in r["runs"] if row["state"] == "なし")["shares"]
            for row in r["runs"]:
                if row["state"] == "なし" or abs(row["level"] - lv) > 1e-9:
                    continue
                inc = {s: row["shares"][s]["word"] - base[s]["word"] for s in states}
                ok.append(max(inc, key=inc.get) == row["state"])
        acc[str(lv)] = float(np.mean(ok))
    summary["E2"] = {"word_share": {k: {g: float(np.mean(v)) for g, v in zip(groups, vs)} for k, vs in ser_w.items()},
                     "assoc8_share": {k: {g: float(np.mean(v)) for g, v in zip(groups, vs)} for k, vs in ser_a.items()},
                     "decode_accuracy": acc, "chance": 1 / len(states)}


def e3(summary):
    runs = load("e3_surprise_seed{s}.json")
    if not runs:
        return
    conds = ["none", "tag", "learn", "full", "focus", "insight"]
    names = ["どちらもなし", "印だけ", "学ぶだけ", "印＋学ぶ", "1組ずつ＋学ぶ", "わかった時だけ学ぶ"]
    conds_names = [(c, n) for c, n in zip(conds, names) if all(c in r["conds"] for r in runs)]
    conds, names = [c for c, _ in conds_names], [n for _, n in conds_names]
    co = [[float(np.mean(list(r["conds"][c]["pair_co_ignition"].values()))) for r in runs if c in r["conds"]] for c in conds]
    def rank_gain(r, c):
        a0, a1 = r["conds"][c]["after_hearing"], r["conds"][c]["after_thinking"]
        return float(np.mean([a1[k]["rank"] <= a0[k]["rank"] - 3 for k in a0]))   # 思い出しの順位は何もしなくても ±3 位ほどゆれる
    def worse(r, c):
        a0, a1 = r["conds"][c]["after_hearing"], r["conds"][c]["after_thinking"]
        return float(np.mean([a1[k]["rank"] >= a0[k]["rank"] + 3 for k in a0]))
    imp = [[rank_gain(r, c) for r in runs if c in r["conds"]] for c in conds]
    wor = [[worse(r, c) for r in runs if c in r["conds"]] for c in conds]
    side = [[r["conds"][c]["side_effect_rel"] for r in runs if c in r["conds"]] for c in conds]
    tshare = [[r["conds"][c]["tagged_time_share"] for r in runs] for c in conds]
    cv = P.Canvas(1700, 560, "E3 驚いたことを、あとで自分から考え直して覚えるか（30秒×3個体、驚いた組4つ）")
    P.bars(cv, (20, 110, 820, 540), names, {"驚いた概念が燃えていた割合": tshare, "驚いた組の2つが同時に燃えた時間": co},
           ymax=0.6, subtitle="考え直した量")
    P.bars(cv, (860, 110, 1680, 540), names, {"思い出しの順位が3位以上上がった組": imp, "3位以上下がった組": wor,
                                              "関係ない連想の変化": side}, ymax=1.0, subtitle="覚えたか（手がかり→2つ目の語）")
    cv.save(R / "fig_e3_surprise.png")
    summary["E3"] = {n: {"tagged_time": float(np.mean(t)), "co_ignition": float(np.mean(a)),
                         "rank_improved": float(np.mean(b)), "rank_worse": float(np.mean(w)),
                         "side_effect": float(np.mean(s)), "improved_per_seed": b}
                     for n, t, a, b, w, s in zip(names, tshare, co, imp, wor, side)}


def e4(summary):
    out = {}
    series = {}
    for tag, label in [("_off120", "問いを作業記憶に保つだけ"), ("_conj", "＋両方から届く概念を強める（H11b）")]:
        runs = load("e4_bridge_seed{s}" + tag + ".json")
        runs = [r for r in runs if len(r["trials"]) >= 20]
        if not runs:
            continue
        out[label] = {k: float(np.mean([r["summary"][k] for r in runs])) for k in ("両方", "Aだけ", "Bだけ", "chance")}
        out[label]["n_seeds"] = len(runs)
        out[label]["n_trials"] = int(sum(len(r["trials"]) for r in runs))
        series[label] = [[r["summary"][k] for r in runs] for k in ("両方", "Aだけ", "Bだけ")]
    if not series:
        return
    cv = P.Canvas(1100, 560, "E4 2つの概念をつなぐ答えを、考えて見つけるか（3秒ずつ）")
    chance = float(np.mean([v["chance"] for v in out.values()]))
    P.bars(cv, (20, 110, 1080, 540), ["AとBの両方を保つ", "Aだけ保つ", "Bだけ保つ"], series, ymax=0.5,
           subtitle="答え（いちばん長く燃えた概念）がAともBとも一緒に経験した概念だった割合", chance=chance)
    cv.save(R / "fig_e4_bridge.png")
    summary["E4"] = out


def e5(summary):
    runs = load("e5_day_seed{s}.json")
    if not runs:
        return
    r = runs[0]
    tr = r["trace"]
    xs = [x["t"] / 1000 for x in tr]
    cv = P.Canvas(1300, 700, f"E5 ひとりで過ごす1日（個体 {r['seed']}）：状態と、考えの中に出た言葉")
    P.lines(cv, (20, 110, 1280, 380), xs, {"さみしさ": [x["さみしさ"] for x in tr], "眠気": [x["眠気"] for x in tr]},
            ymax=1.0, subtitle="身体と気持ちの状態（0〜1）", xlabel="秒")
    P.lines(cv, (20, 440, 1280, 690), xs, {"舞台に「さみしい」": [1.0 if "さみしい" in x["on"] else 0 for x in tr],
                                           "舞台に「眠い」": [0.5 if "眠い" in x["on"] else 0 for x in tr]},
            ymax=1.0, subtitle="その秒に舞台で燃えていたか（棒）", xlabel="秒", step=True,
            marks=[(u["t"] / 1000, "話") for u in r["utterances"] if u["aloud"]])
    cv.save(R / "fig_e5_day.png")
    ns = load("e5_day_seed{s}_nosleep.json")
    def top3(rr):
        vals = [v for ep in rr.values() for v in ep.values()]
        return float(np.mean([v <= 3 for v in vals]))
    if ns:
        cv2 = P.Canvas(900, 520, "E5 翌朝の思い出し：海馬を消して皮質だけで（今日の出来事3つ、7語）")
        P.bars(cv2, (20, 110, 880, 500), ["眠った", "眠らない（対照）"],
               {"手がかりから3位以内に出た語の割合": [[top3(x["recall_cortex"]) for x in runs],
                                                [top3(x["recall_cortex"]) for x in ns]]}, ymax=1.0,
               subtitle="118概念中、残りの語が何位に出たか")
        cv2.save(R / "fig_e5_recall.png")
        summary["E5_recall_cortex_top3"] = {"sleep": [top3(x["recall_cortex"]) for x in runs],
                                            "no_sleep": [top3(x["recall_cortex"]) for x in ns]}
    summary["E5"] = {f"seed{x['seed']}": {"r10": x["r10"], "r2_linked": x["r2_linked"],
                                          "n_aloud": sum(1 for u in x["utterances"] if u["aloud"]),
                                          "n_inner": sum(1 for u in x["utterances"] if not u["aloud"]),
                                          "recall": x["recall"], "recall_cortex": x.get("recall_cortex")} for x in runs}


def e6(summary):
    runs = load("e6_temperament_seed{s}.json")
    if not runs:
        return
    cv = P.Canvas(1100, 560, "E6 気質のちがう6個体：2回目のくせから1回目の個体を当てられるか（40秒×2回）")
    labels = [f"経験{r['seed']}" for r in runs]
    P.bars(cv, (20, 110, 520, 540), labels, {"当てた割合": [[r["identify_accuracy"]] for r in runs]}, ymax=1.0,
           subtitle="個体の当てやすさ", chance=runs[0]["chance"])
    P.bars(cv, (560, 110, 1080, 540), labels, {"同じ個体の1回目と2回目": [[r["dist_within"]] for r in runs],
                                              "ちがう個体どうし": [[r["dist_between"]] for r in runs]},
           ymax=4.0, pct=False, subtitle="くせの距離（小さいほど似ている）")
    cv.save(R / "fig_e6_temperament.png")
    summary["E6"] = {"identify_accuracy": [r["identify_accuracy"] for r in runs], "chance": runs[0]["chance"],
                     "dist_within": [r["dist_within"] for r in runs], "dist_between": [r["dist_between"] for r in runs]}


def e7(summary):
    runs = load("e7_rumination_seed{s}.json")
    if not runs:
        return
    lrs = ["0.0", "0.02", "0.05"]
    labels = ["学習なし", "学ぶ速さ0.02", "学ぶ速さ0.05"]
    cv = P.Canvas(1100, 560, "E7 燃えている概念をすべて学ばせながら考えると（30秒×3個体）")
    P.bars(cv, (20, 110, 520, 540), labels, {"出てきた概念の種類": [[r[l]["unique"] for r in runs] for l in lrs]},
           ymax=100, pct=False, subtitle="出てきた概念の種類（全118）")
    P.bars(cv, (560, 110, 1080, 540), labels, {"同じ話題への逆戻り": [[r[l]["repeat"] for r in runs] for l in lrs],
                                              "連想の結合の変化": [[r[l]["assoc_change"] for r in runs] for l in lrs]},
           ymax=1.0, subtitle="逆戻りと、連想の結合が30秒で変わった量")
    cv.save(R / "fig_e7_rumination.png")
    summary["E7"] = {l: {k: float(np.mean([r[l][k] for r in runs])) for k in ("unique", "repeat", "assoc_change", "topics_per_min")}
                     for l in lrs}


def e8(summary):
    base = load("e1_topics_seed{s}.json")
    sp = load("e1_topics_seed{s}_sparse.json")
    r7b, r7s = load("e7_rumination_seed{s}.json"), load("e7_rumination_seed{s}_sparse.json")
    e4b, e4s = load("e4_bridge_seed{s}_off120.json"), load("e4_bridge_seed{s}_sparse_off120.json")
    if not (base and sp):
        return
    g = lambda runs, k: [r["conds"]["いまの脳"][k] for r in runs]  # noqa: E731
    cv = P.Canvas(1500, 560, "E8 考えの舞台で一度に燃える概念を減らす（皮質→舞台の結合 3.0 → 1.5）")
    P.bars(cv, (20, 110, 700, 540), ["話題の大きさ（概念数）", "2分で出た概念の種類（÷10）"],
           {"いまの脳": [g(base, "topic_size"), [v / 10 for v in g(base, "unique_concepts")]],
            "かたまりを小さく": [g(sp, "topic_size"), [v / 10 for v in g(sp, "unique_concepts")]]},
           ymax=12, pct=False, subtitle="話題の大きさと広がり（120秒×3個体）")
    groups, ser = ["逆戻り", "問いを保つだけで正解（E4）"], {}
    if e4b and e4s:
        ser = {"いまの脳": [g(base, "repeat_rate"), [r["summary"]["両方"] for r in e4b]],
               "かたまりを小さく": [g(sp, "repeat_rate"), [r["summary"]["両方"] for r in e4s]]}
        P.bars(cv, (740, 110, 1480, 540), groups, ser, ymax=0.7, subtitle="同じ話題への逆戻り と 2つの問いをつなぐ答え")
    cv.save(R / "fig_e8_sparse.png")
    out = {"base": {k: float(np.mean(g(base, k))) for k in ("topic_size", "unique_concepts", "repeat_rate", "follow_topic", "null_random_time", "null_random_concept")},
           "sparse": {k: float(np.mean(g(sp, k))) for k in ("topic_size", "unique_concepts", "repeat_rate", "follow_topic", "null_random_time", "null_random_concept")}}
    if e4s:
        out["E4_sparse_hold_only"] = {k: float(np.mean([r["summary"][k] for r in e4s])) for k in ("両方", "Aだけ", "Bだけ", "chance")}
    if r7s:
        out["E7_sparse"] = {l: {k: float(np.mean([r[l][k] for r in r7s])) for k in ("unique", "repeat", "assoc_change")} for l in r7s[0]}
    e2s = load("e2_body_seed{s}_sparse.json")
    if e2s:
        sh = {}
        for st in BODY_WORDS:
            sh[BODY_WORDS[st]] = {
                "なし": float(np.mean([row["shares"][st]["word"] for r in e2s for row in r["runs"] if row["state"] == "なし"])),
                "1.0": float(np.mean([row["shares"][st]["word"] for r in e2s for row in r["runs"] if row["state"] == st and row["level"] == 1.0]))}
        out["E2_sparse_word_share"] = sh
    e5s = load("e5_day_seed{s}_sparse.json")
    if e5s:
        out["E5_sparse"] = {f"seed{x['seed']}": {"r10": x["r10"], "r2_linked": x["r2_linked"],
                                                 "n_aloud": sum(1 for u in x["utterances"] if u["aloud"]),
                                                 "n_inner": sum(1 for u in x["utterances"] if not u["aloud"]),
                                                 "recall_cortex": x.get("recall_cortex")} for x in e5s}
    summary["E8"] = out


def e9(summary):
    runs, ns = load("e5_day_seed{s}_h14.json"), load("e5_day_seed{s}_h14_nosleep.json")
    base = load("e5_day_seed{s}_sparse.json")
    if not runs:
        return
    def top3(rr):
        vals = [v for ep in rr.values() for v in ep.values()]
        return float(np.mean([v <= 3 for v in vals]))
    def inner60(x):
        return sum(1 for u in x["utterances"] if not u["aloud"] and u["t"] <= 62000)
    out = {"inner_first_60s": {"h14": [inner60(x) for x in runs], "before": [inner60(x) for x in base]},
           "recall_cortex_top3": {"sleep": [top3(x["recall_cortex"]) for x in runs],
                                  "no_sleep": [top3(x["recall_cortex"]) for x in ns]},
           "r10": {f"seed{x['seed']}": x["r10"] for x in runs},
           "r2_linked": [x["r2_linked"] for x in runs]}
    cv = P.Canvas(1200, 560, "E9 起きて聞いたときの皮質の学習を弱める（H14、かたまりを小さくした脳で3個体）")
    P.bars(cv, (20, 110, 560, 540), ["弱める前", "弱めた後（0.3倍）"],
           {"ひとりの60秒に心の中で言ったひと言の数": [out["inner_first_60s"]["before"], out["inner_first_60s"]["h14"]]},
           ymax=20, pct=False, subtitle="話題が動いたか")
    if ns:
        P.bars(cv, (600, 110, 1180, 540), ["眠った", "眠らない"],
               {"翌朝、皮質だけで3位以内に出た語": [out["recall_cortex_top3"]["sleep"], out["recall_cortex_top3"]["no_sleep"]]},
               ymax=1.0, subtitle="眠りで皮質に移ったか")
    cv.save(R / "fig_e9_cortex_once.png")
    summary["E9"] = out


def e10(summary):
    h14, plus = load("e5_day_seed{s}_h14.json"), load("e5_day_seed{s}_plus.json")
    e2b, e2p = load("e2_body_seed{s}_sparse.json"), load("e2_body_seed{s}_plus.json")
    if not (plus and e2p):
        return
    def share(runs, state, lv):
        return [float(np.mean([row["shares"][state]["word"] for row in r["runs"]
                               if row["state"] == state and abs(row["level"] - lv) < 1e-9])) for r in runs]
    out = {"E2_word_share": {}, "E5": {}}
    for st in ("さみしさ", "好奇心"):
        out["E2_word_share"][BODY_WORDS[st]] = {"元の経験_0.5": share(e2b, st, 0.5), "元の経験_1.0": share(e2b, st, 1.0),
                                                 "足した経験_0.5": share(e2p, st, 0.5), "足した経験_1.0": share(e2p, st, 1.0)}
    for name, runs in (("元の経験", h14), ("足した経験", plus)):
        out["E5"][name] = {"lonely_on_when_high": [x["r10"]["さみしい"]["on_when_high"] for x in runs],
                           "lonely_corr": [x["r10"]["さみしい"]["corr"] for x in runs],
                           "sleepy_corr": [x["r10"]["眠い"]["corr"] for x in runs],
                           "r2_linked": [x["r2_linked"] for x in runs],
                           "recall_cortex": [x.get("recall_cortex") for x in runs]}
    cv = P.Canvas(1300, 560, "E10 さみしい・知りたいの出来事を14個足して学ぶと（かたまりを小さくした脳、3個体）")
    P.bars(cv, (20, 110, 640, 540), ["さみしい（状態1.0）", "知りたい（状態1.0）"],
           {"元の経験": [share(e2b, "さみしさ", 1.0), share(e2b, "好奇心", 1.0)],
            "足した経験": [share(e2p, "さみしさ", 1.0), share(e2p, "好奇心", 1.0)]},
           ymax=0.8, subtitle="E2：状態の言葉が舞台で燃えていた時間")
    if h14:
        P.bars(cv, (680, 110, 1280, 540), ["さみしさが高い秒に「さみしい」", "さみしさが理由の話しかけの中身"],
               {"元の経験": [out["E5"]["元の経験"]["lonely_on_when_high"], [v or 0 for v in out["E5"]["元の経験"]["r2_linked"]]],
                "足した経験": [out["E5"]["足した経験"]["lonely_on_when_high"], [v or 0 for v in out["E5"]["足した経験"]["r2_linked"]]]},
               ymax=1.0, subtitle="E5：1日のデモで、さみしさが考えと言葉に出たか")
    cv.save(R / "fig_e10_experience.png")
    summary["E10"] = out


def e11(summary):
    conds = [("_plus", "E10"), ("_plus_sal0", "気になる印を切る"), ("_plus_np2", "H15 p=2"),
             ("_plus_np6", "H15 p=6（修正前）"), ("_plus_np6_fix", "H15 p=6＋修正"),
             ("_plus_np6_fix_int50", "＋H16 50mV"), ("_plus_np6_fix_int100", "＋H16 100mV")]
    data = {}
    for tag, name in conds:
        runs = load("e5_day_seed{s}" + tag + ".json")
        if runs:
            data[name] = runs
    if "H15 p=6＋修正" not in data:
        return
    names = list(data)
    hi = [[x["r10"]["さみしい"]["on_when_high"] for x in data[n]] for n in names]
    link = [[x["r2_linked"] or 0 for x in data[n]] for n in names]
    sur = [[float(any(u["aloud"] and u["reason"].startswith("気になっていた") for u in x["utterances"])) for x in data[n]]
           for n in names]
    cv = P.Canvas(1700, 560, "E11・E12 さみしいのに、さみしさを考えない・話さない理由（1日のデモ、3個体）")
    P.bars(cv, (20, 110, 1680, 540), names, {"さみしさが高い秒に「さみしい」が燃えた": hi,
                                              "さみしさが理由の話しかけの中身がつながった": link,
                                              "驚いた組を考え直して話しかけた個体": sur},
           ymax=1.0, subtitle="気になる印との注意の取り合い（H15）、わかった瞬間の学習のバグ修正、話す前の準備（H16）")
    cv.save(R / "fig_e11_need.png")

    def top3(rc):
        v = [r for ep in rc.values() for r in ep.values()]
        return sum(r <= 3 for r in v) / len(v)
    nos = load("e5_day_seed{s}_plus_np6_fix_nosleep.json")
    summary["E11"] = {n: {"lonely_on_when_high": h, "r2_linked": l, "surprise_talk": u,
                          "lonely_corr": [x["r10"]["さみしい"]["corr"] for x in data[n]],
                          "sleepy_corr": [x["r10"]["眠い"]["corr"] for x in data[n]],
                          "recall_cortex_top3": [top3(x["recall_cortex"]) for x in data[n]]}
                      for n, h, l, u in zip(names, hi, link, sur)}
    if nos:
        summary["E11"]["H15 p=6＋修正・眠らない"] = {"recall_cortex_top3": [top3(x["recall_cortex"]) for x in nos]}
    longs = load("e8_r1_long_seed{s}.json")
    if longs:
        summary["E8_R1_10min"] = {k: [x[k] for x in longs] for k in
                                  ("ignited_fraction", "cortex_max_hz", "unique_concepts", "follow", "null", "repeat")}


def e14(summary):
    conds = [("_trace", "そのまま"), ("_down", "H18（合計を戻す）"), ("_down_inter", "H18＋交互の再生（H22）"),
             ("_down_habit30", "H18＋日をまたぐ慣れ（H23）"), ("_down_slr0.5", "H18＋眠る学習0.5倍"), ("_down_slr0.3", "H18＋眠る学習0.3倍"), ("_nolearn", "何も学ばない")]
    data = {}
    for tag, name in conds:
        runs = load("e14_days_seed{s}" + tag + ".json")
        if runs:
            data[name] = [r["days"] for r in runs]
    if "そのまま" not in data:
        return
    names = list(data)
    rec = [[float(np.mean(d[-1]["recall_by_day"])) for d in data[n]] for n in names]
    div12 = [[float(np.mean([x["unique_on"] for x in d[:2]])) / 144 for d in data[n]] for n in names]
    div45 = [[float(np.mean([x["unique_on"] for x in d[3:]])) / 144 for d in data[n]] for n in names]
    cv = P.Canvas(1700, 560, "E14 5日間暮らすと：覚えることと、考えが広いことの釣り合い（3個体）")
    P.bars(cv, (20, 110, 1680, 540), names, {"5日目の翌朝に各日の出来事を思い出せた割合": rec,
                                              "40秒で舞台に出た概念の割合（1〜2日目）": div12,
                                              "同じく4〜5日目": div45},
           ymax=1.0, subtitle="概念の割合は全144概念に対して。学習を弱めるほど考えは広いままだが、思い出せなくなる")
    cv.save(R / "fig_e14_days.png")
    summary["E14"] = {n: {"recall_day5": r, "unique_day12": [v * 144 for v in a], "unique_day45": [v * 144 for v in b]}
                      for n, r, a, b in zip(names, rec, div12, div45)}


def main():
    summary = {}
    for f in (e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e14):
        f(summary)
    (R / "autonomy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
