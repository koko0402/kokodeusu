"""仮説H19・H20：言葉が体の感じと結びつくか。先生が去った後、自分たちで言葉を作って通じ合うか（2026-12-22）。

body_life.py で暮らし方を覚えた体（結合は固定）に、言葉の回路（brain/core/words.py）をつなぐ。

  teach  教師あり。体の時間で1秒に1回、先生がその時の体の状態に合わせて話しかけ、手本を示す。
         間違えたら同じ質問をあと2回までやり直す。夜は、教わった場面をでたらめな順に復習する。猫と本棚の名前だけは教えない（先生も黙る）
  test   先生なし・学習なし。別の始まり方をした暮らしの中で、同じ種類の問いかけに答えられるか。
         対照：体の感じだけを別の場面・別の個体のものにすり替える
  free   教師なし。先生はいない。近くにいる仲間どうしが勝手に話す。聞いた言葉と、見えている
         「相手がしていること」が一緒に発火したら結ぶだけ。正解も点数も、4体には知らされない
         対照：deaf＝人の言葉から学ばない ／ untaught＝先生に教わっていない4体

  話しているあいだ（約0.1〜0.4秒）体の時間は止めている。声は文字のまま届く（音の聞き分けは扱わない）。
  「聞いた側は、相手が何をしているか見て分かる」は作り込み。

使い方： python experiments/talk_life.py --box 0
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
from brain.core.body_drive import A, N, BodyBrains, DriveConfig  # noqa: E402
from brain.core.garden import Garden  # noqa: E402
from brain.core.words import SELF, THETA, Words  # noqa: E402

NEED_WORDS = [["おなか", "すいた"], ["つかれた"], ["さみしい"], ["ひま"]]
DO_WORDS = [["ごはん", "食べてる"], ["寝てる"], ["みんな", "話してる"]]
GO_WORDS = [["ごはん"], ["ふとん"], ["みんな"]]
INVITE = [["ごはん", "食べよう"], ["ふとん", "寝よう"], ["みんな", "話そう"]]
GREET = {"おはよう": "おはよう", "ありがとう": "どういたしまして", "またね": "またね"}


def lesson(body, i: int, rng, kind: str | None = None):
    """先生のひと言と手本を1つ作る。戻り値 (種類, 聞くひと言, 手本, 連れて行く行動)"""
    lv, d = body.level[i], int(body.doing[i])
    a = int(np.argmax(body.r_act[i]))
    kinds = ["はい・いいえ"] * 3 + ["気分"] * 2 + [ "自分から", "誘い", "困りごと", "あいさつ"]
    if d >= 0:
        kinds += ["何してる"] * 2
    if d < 0 and a <= 2 and body.r_act[i, a] > 20:
        kinds += ["どこ行く"] * 2
    kind = kind or str(rng.choice(kinds))
    # 先生にも見分けられないとき（境すれすれ、2つがほぼ同じ強さ）は聞かない
    srt = np.sort(lv)
    if kind in ("気分", "自分から") and (abs(srt[-1] - THETA) < 0.06 or (srt[-1] > THETA and srt[-1] - srt[-2] < 0.06)):
        kind = "はい・いいえ"
    top = int(lv.argmax())
    feel = NEED_WORDS[top] if lv[top] > THETA else ["元気"]
    if kind == "はい・いいえ":
        clear = np.flatnonzero(np.abs(lv - THETA) > 0.06)
        if not len(clear):
            return lesson(body, i, rng, "あいさつ")
        # 「うん」が正しい問いと「ううん」が正しい問いが、なるべく半々になるように選ぶ
        yes, no = [q for q in clear if lv[q] > THETA], [q for q in clear if lv[q] <= THETA]
        q = int(rng.choice(yes if yes and (not no or rng.random() < 0.5) else no))
        return kind, NEED_WORDS[q] + ["？"], ["うん"] if lv[q] > THETA else ["ううん"], -1
    if kind == "気分":
        return kind, [["元気", "？"], ["どうしたの", "？"]][rng.integers(2)], feel, -1
    if kind == "自分から":
        return kind, [SELF], feel, -1
    if kind == "誘い":
        k = int(rng.integers(3))
        return kind, INVITE[k], ["いいよ"], k
    if kind == "困りごと":
        k = int(rng.integers(3))
        return kind, NEED_WORDS[k], INVITE[k], -1
    if kind == "何してる":
        return kind, ["何", "してるの", "？"], (DO_WORDS[d] if d < 3 else []), -1
    if kind == "どこ行く":
        return kind, ["どこ", "行くの", "？"], GO_WORDS[a], -1
    w = str(rng.choice(list(GREET)))
    return "あいさつ", [w], [GREET[w]], -1


def right(les, out, go) -> bool:
    ok = out == les[2]
    if les[3] >= 0:
        ok = ok and int(go.argmax()) == les[3] and go.max() > 0.3
    return bool(ok)


# ---- 体 ----
def make_body(garden: Garden, box: int, seed: int) -> BodyBrains:
    b = BodyBrains(garden, 1, seed, DriveConfig(learn=False))
    w = np.load(ROOT / "results/body_life/learn_1.npz")["w"][-1][box * 4:box * 4 + 4]
    b.w[:] = np.repeat(np.repeat(w, N, axis=1), N, axis=2)
    return b


def run(b: BodyBrains, ms: int) -> None:
    for _ in range(ms):
        b.step()


# ---- 教師あり ----
def drill(w: Words, s, les: list) -> list[bool]:
    """1問。間違えた個体だけ、同じ問いをあと2回までやり直す。戻り値は1回目が正しかったか"""
    heard, tgt, act = [x[1] for x in les], [x[2] for x in les], np.array([x[3] for x in les])
    first = None
    for _ in range(3):
        out, go = w.say(s, heard, tgt, act, learn=True)
        ok = [right(x, o, g) for x, o, g in zip(les, out, go)]
        first = first or ok
        heard = [[] if o else h for h, o in zip(heard, ok)]
        if all(ok):
            break
    return first


def teach(w: Words, b: BodyBrains, day: int, night: int, rng, book: list) -> None:
    """昼：暮らしながら教わる。夜：これまでに教わった場面（体の感じ・問い・手本）を、でたらめな順に思い出して復習する。
    昼だけだと、直前の似た場面に引きずられて前に覚えたことを忘れる（続けて起きる場面は、体の状態がほぼ同じなため）。"""
    for _ in range(day):
        run(b, 1000)
        les = [lesson(b, i, rng) for i in range(4)]
        s = w.sense(b)
        drill(w, s, les)
        book.append((s, les))
    shelf: list[dict] = [{} for _ in range(4)]
    for j, (_, les) in enumerate(book):
        for i, x in enumerate(les):
            shelf[i].setdefault("名のない物" if not x[2] else x[0] + (x[2][0] if x[0] == "はい・いいえ" else ""), []).append(j)
    for _ in range(night):
        # 種類をくじで決めてから、その種類の場面を1つ思い出す（めったにない場面も同じだけ復習する）
        pick = []
        for i in range(4):
            by = shelf[i][str(rng.choice(sorted(shelf[i])))]
            pick.append(book[by[int(rng.integers(len(by)))]])
        drill(w, np.stack([p[0][i] for i, p in enumerate(pick)]), [p[1][i] for i, p in enumerate(pick)])


def test(w: Words, garden: Garden, box: int, n: int, seed: int, swap: bool = False) -> list:
    """swap：体の感じだけ、別の場面・別の個体のものにすり替える（問いと正解は本人のまま）"""
    b, rng = make_body(garden, box, seed), np.random.default_rng(seed)
    run(b, 20000)
    qs = []
    for _ in range(n):
        run(b, 1000)
        qs.append((w.sense(b), [lesson(b, i, rng) for i in range(4)]))
    rows = []
    for k, (s, les) in enumerate(qs):
        if swap:
            s = np.roll(qs[(k + n // 2) % n][0], 1, axis=0)
        out, go = w.say(s, [x[1] for x in les])
        rows += [[i, x[0], x[1], x[2], o, right(x, o, g)] for i, (x, o, g) in enumerate(zip(les, out, go))]
    return rows


# ---- 教師なし ----
def free(w: Words, b: BodyBrains, minutes: float, rng, deaf: bool, log: list, every: int = 1, rec=None) -> list:
    """every 秒ごとに、近く（6m以内）の2体が1組、話すことがある。"""
    w.coin = True
    agree = []
    pull = np.zeros((4, A), np.float32)         # 誘いにのったときの、体への後押し
    for n in range(int(minutes * 60)):
        for _ in range(10):
            b.thought = pull * 6.0
            run(b, 100)
            pull *= 0.97
            if rec:
                rec(b)
        if n % 60 == 59:
            agree.append(names(w))
        if n % every:
            continue
        i = int(rng.integers(4))
        near = [j for j in range(4) if j != i and np.hypot(b.x[i] - b.x[j], b.z[i] - b.z[j]) < 6.0]
        t = round(b.t / 1000, 1)
        s = w.sense(b)
        one = lambda k, h: [h if m == k else [] for m in range(4)]  # noqa: E731
        d = int(b.doing[i])
        if d >= 0 and rng.random() < 0.6:
            # i が何かをしている。近くの j がたずねる（いなければ、ひとりごと）
            j = int(rng.choice(near)) if near else -1
            out = w.say(s, one(i, ["何", "してるの", "？"]))[0][i]
            log.append([t, i, j, "名前", d, ["何", "してるの", "？"], out])
            for word in dict.fromkeys(out):
                w.associate(i, word, d)
                if j >= 0 and not deaf:
                    w.associate(j, word, d)     # 声と、見えている行動が一緒に発火
        elif near and rng.random() < 0.5:
            # 自分から話す → 聞いた相手が返す → 誘いなら、それにも返して体が動く
            j = int(rng.choice(near))
            talk = [w.say(s, one(i, [SELF]))[0][i]]
            for who in (j, i):
                if not talk[-1]:
                    break
                o, go = w.say(s, one(who, talk[-1]))
                talk.append(o[who])
                pull[who] = np.where(go[who] > 0.3, 1.0, pull[who])
            log.append([t, i, j, "会話", int(b.level[i].argmax()) if b.level[i].max() > THETA else -1, [], talk])
    w.coin = False
    b.thought = 0.0
    return agree


def names(w: Words) -> list:
    """個体ごとに、していること5つをいちばん強く表す言葉（まだなければ空）"""
    L = w.lex
    return [[w.vocab[int(L[i, :, k].argmax())] if L[i, :, k].max() > 0.3 else "" for k in range(A)] for i in range(4)]


def go_by_word(w: Words, garden: Garden, box: int, seed: int, reps: int, rng) -> list:
    """欲求を同じにそろえ、仲間が猫・本棚などを呼ぶ言葉を聞かせると、体はどこへ向かおうとするか"""
    b, rows, nm = make_body(garden, box, seed), [], names(w)
    run(b, 1000)
    for _ in range(reps):
        for k in range(A):
            speaker = [(i + 1 + int(rng.integers(3))) % 4 for i in range(4)]
            heard = [nm[j][k] for j in speaker]
            mean = np.stack([w.understand(i, [h] if h else []) for i, h in enumerate(heard)])
            b.act.reset()
            b.nmda[:] = 0
            b.slow[:] = rng.standard_normal((4, A)) * b.cfg.slow_noise
            b.doing[:] = -1
            score = np.zeros((4, A))
            for t in range(1000):
                b.level[:] = 0.3
                b.thought = mean * 8.0 if t < 500 else 0.0
                b.step()
                if t >= 300:
                    score += b.r_act
            rows += [[i, k, heard[i], int(score[i].argmax()) if score[i].max() > 3500 else -1] for i in range(4)]
    return rows


def rate(rows: list) -> dict:
    ks = sorted({r[1] for r in rows})
    return {k: round(float(np.mean([r[5] for r in rows if r[1] == k])), 2) for k in ks} | {"全体": round(float(np.mean([r[5] for r in rows])), 3)}


def learn_talk(w: Words, g: Garden, a, res: dict, rng, say) -> None:
    b, book = make_body(g, a.box, 700 + a.box), []
    res["curve"] = []
    for d in range(a.days):
        w.lr = 0.4 if d < a.days * 0.5 else 0.15                # 慣れてきたら、直す幅を小さく
        teach(w, b, 120, 280, rng, book)
        r = rate(test(w, g, a.box, 25, 600 + a.box + d))         # 先生なしの小テスト（毎回ちがう暮らし）
        res["curve"].append([(d + 1) * 400, r["全体"]])
        say("教える", d + 1, "日目", r)
    for name, swap in (("試験", False), ("試験_体の感じをすり替え", True)):
        res[name] = test(w, g, a.box, a.n, 800 + a.box, swap)
        say(name, rate(res[name]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=int, default=0)
    ap.add_argument("--days", type=int, default=10, help="教わる日数（1日＝昼120問＋夜の復習280問）")
    ap.add_argument("--free", type=float, default=25, help="教師なしの長さ（分）")
    ap.add_argument("--n", type=int, default=100, help="試験の問いかけの数（1体あたり）")
    ap.add_argument("--out", type=Path, default=ROOT / "results/talk_life")
    ap.add_argument("--resume", action="store_true", help="教師ありは前の結果を使い、教師なしだけ回す")
    ap.add_argument("--conds", nargs="+", default=["free", "deaf", "untaught"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g, rng = Garden(), np.random.default_rng(a.box + 70)
    res: dict = {"box": a.box, "days": a.days}
    say = lambda *x: print(*x, f"{time.time() - t0:.0f}秒", flush=True)  # noqa: E731

    w = Words(4, a.box)
    keep, part = ROOT / f"results/words_seed{a.box}.npz", a.out / f"teach_{a.box}.json"     # 教師ありの結果（後半だけやり直せる）
    if a.resume:
        z = np.load(keep)
        w.w_out[:], w.h_mean[:] = z["w_out"], z["h_mean"]
        res = json.loads(part.read_text()) if part.exists() else res | {"curve": [], "試験": [], "試験_体の感じをすり替え": []}
    else:
        learn_talk(w, g, a, res, rng, say)
        np.savez_compressed(keep, w_out=w.w_out, h_mean=w.h_mean)
        part.write_text(json.dumps(res, ensure_ascii=False, default=lambda o: o.item()))

    base = w.w_out.copy()
    for cond in a.conds:
        w.w_out[:] = 0 if cond == "untaught" else base
        w.lex[:] = 0
        b, log, r = make_body(g, a.box, 900 + a.box), [], np.random.default_rng(a.box + 90)
        w.rng = np.random.default_rng(a.box + 91)
        ag = free(w, b, a.free, r, cond == "deaf", log)
        rows = go_by_word(w, g, a.box, 950 + a.box, 10, r)
        res[cond] = {"names": ag, "log": log, "go": rows, "lex": w.lex.round(3).tolist() if cond == "free" else None}
        say(cond, ag[-1], "猫・本棚へ向いた割合", np.mean([x[1] == x[3] for x in rows if x[1] >= 3]), "ほか", np.mean([x[1] == x[3] for x in rows if x[1] < 3]))
        if cond == "free":
            res["試験_教師なしの後"] = test(w, g, a.box, a.n, 800 + a.box)
            say("教師なしの後の試験", rate(res["試験_教師なしの後"]))
    (a.out / f"talk_{a.box}.json").write_text(json.dumps(res | {"vocab": w.vocab}, ensure_ascii=False, default=lambda o: o.item()))


if __name__ == "__main__":
    main()
