"""「なんで？」の実験（仮説H21〜H23）。

毎日：暮らしの中で15場面を見る → 先生と話す時間に2回だけ質問できる → 夜にひとりで考える。
これを30日。条件ごとに5個体ずつ（でたらめの種が違うだけで、生まれつきは同じ）。

  好奇心＋考える   知りたさで聞く相手を選び、夜は順番の記憶から理由を考える（全部あり）
  好奇心だけ       夜に考えない
  でたらめに聞く   見たことのある、わからない出来事からでたらめに選んで聞く
  聞かない         質問しない。先生が2回、でたらめな「AだからB」を教えてくれる（同じ回数だけ教わる）
  考えるだけ       先生と話さない。見たことと夜の考えだけ
  とことん続けて聞く 好奇心＋考える。答えに出てきた原因を、さらに「じゃあなんで？」と強く追いかける
  答えない先生     好奇心＋考える。ただし先生は8割「わからない」と返す（H23）

測るもの（毎日の終わり）
  なんで？の試験   理由のある出来事すべてに「なんで？」と聞き、1つめの答えが本当の原因か
  まちがい         自信をもって答えたのに本当の原因ではない割合
  深い答え         2段以上さかのぼれる出来事で、2段とも正しくつなげて答えられた割合
  質問の数、続けて聞いた「じゃあなんで？」の数、自分で考えて信じた理由の正しさ
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brain.core.why import WhyMind, load_world, scene  # noqa: E402

CONDS = {
    "好奇心＋考える": dict(curious=True, think=True, ask="curious", teacher=1.0),
    "好奇心だけ": dict(curious=True, think=False, ask="curious", teacher=1.0),
    "でたらめに聞く": dict(curious=False, think=False, ask="random", teacher=1.0),
    "聞かない": dict(curious=False, think=False, ask="passive", teacher=1.0),
    "考えるだけ": dict(curious=False, think=True, ask="none", teacher=1.0),
    "とことん続けて聞く": dict(curious=True, think=True, ask="curious", teacher=1.0, follow=1.0),
    "答えない先生": dict(curious=True, think=True, ask="curious", teacher=0.2),
}


LIFE_FREQ: np.ndarray | None = None


def life_freq(world) -> np.ndarray:
    """暮らしの中で各出来事をどれくらい見かけるか（2万場面ぶん数えた割合）"""
    rng = np.random.default_rng(999)
    f = np.zeros(world.n)
    for _ in range(20000):
        for e in scene(world, rng):
            f[e] += 1
    return f / f.sum()


def evaluate(m: WhyMind) -> dict:
    w = m.w
    targets = sorted(w.cause)
    right = wrong = 0
    life_ok = life_all = 0.0
    hid_ok = 0
    for b in targets:
        ch = m.explain(b, depth=1)
        life_all += LIFE_FREQ[b]
        if ch:
            if ch[0] in w.cause[b]:
                right += 1
                life_ok += LIFE_FREQ[b]
                hid_ok += bool(w.hidden[ch[0]])
            else:
                wrong += 1
    deep_t = [b for b in targets if any(a in w.cause for a in w.cause[b])]
    deep_ok = 0
    for b in deep_t:
        ch = m.explain(b, depth=2)
        if len(ch) >= 2 and ch[0] in w.cause[b] and ch[1] in w.cause.get(ch[0], []):
            deep_ok += 1
    sb = np.argwhere(m.belief_self)
    sb_ok = sum(1 for a, b in sb if a in w.cause.get(int(b), []))
    n_hid = sum(1 for b in targets if w.hidden[w.cause[b][0]])
    return dict(acc=right / len(targets), wrong=wrong / len(targets), deep=deep_ok / len(deep_t),
                life=life_ok / life_all, hidden=hid_ok / n_hid,
                self_n=int(len(sb)), self_ok=int(sb_ok), gain=float(m.gain))


def run(cond: str, seed: int, days: int, scenes: int, turns: int, world) -> dict:
    c = CONDS[cond]
    m = WhyMind(world, seed=seed, curious=c["curious"], think=c["think"],
                ask_mode="random" if c["ask"] == "random" else "curious", follow=c.get("follow", 0.7))
    rng = np.random.default_rng(seed)
    edges = [(a, b) for b, al in world.cause.items() for a in al]
    hist, asked_log = [], []
    last_learned: set[int] = set()
    for day in range(days):
        for _ in range(scenes):
            m.observe(scene(world, rng))
        n_q = n_follow = n_check = n_check_ok = 0
        if c["ask"] == "passive":
            for _ in range(turns):
                a, b = edges[int(rng.integers(len(edges)))]
                m.learn_cause(a, b)
        elif c["ask"] != "none":
            for _ in range(turns):
                q = m.choose_question()
                if q is None:
                    continue
                kind, b, a = q
                n_q += 1
                if b in last_learned:
                    n_follow += 1
                if rng.random() > c["teacher"]:
                    m.hear_dunno(b)
                    asked_log.append(dict(day=day, kind=kind, b=b, a=a, result="dunno"))
                    continue
                truth = world.cause.get(b)
                rec = m.hear_answer(kind, b, a, truth)
                if kind == "check":
                    n_check += 1
                    n_check_ok += rec["result"] == "yes"
                if truth:
                    last_learned = {truth[0]} if kind == "why" or rec["result"] == "no" else {a}
                rec["day"] = day
                asked_log.append(rec)
        thoughts = m.ponder()
        e = evaluate(m)
        e.update(day=day + 1, asked=n_q, follow=n_follow, check=n_check, check_ok=n_check_ok,
                 thoughts=len(thoughts))
        hist.append(e)
    return dict(cond=cond, seed=seed, hist=hist,
                asked=[dict(day=r["day"], kind=r["kind"], q=world.events[r["b"]],
                            hyp=world.events[r["a"]] if r.get("a", -1) >= 0 else "",
                            result=r.get("result")) for r in asked_log],
                self_beliefs=[(world.events[a], world.events[b], a in world.cause.get(int(b), []))
                              for a, b in np.argwhere(m.belief_self)],
                F=m.F.tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--scenes", type=int, default=15)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--out", default="results/why_curiosity.json")
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(__file__), "..")
    world = load_world(os.path.join(root, "data/why/sekai.txt"))
    global LIFE_FREQ
    LIFE_FREQ = life_freq(world)
    print(f"出来事 {world.n} 個（見えないもの {int(world.hidden.sum())}）、理由のある出来事 {len(world.cause)} 個")
    res = []
    for cond in CONDS:
        for s in range(a.seeds):
            r = run(cond, s, a.days, a.scenes, a.turns, world)
            res.append(r)
        H = np.array([[h["acc"] for h in r["hist"]] for r in res if r["cond"] == cond])
        W = np.array([[h["wrong"] for h in r["hist"]] for r in res if r["cond"] == cond])
        D = np.array([[h["deep"] for h in r["hist"]] for r in res if r["cond"] == cond])
        Q = np.array([[h["asked"] for h in r["hist"]] for r in res if r["cond"] == cond])
        Lf = np.array([[h["life"] for h in r["hist"]] for r in res if r["cond"] == cond])
        Hd = np.array([[h["hidden"] for h in r["hist"]] for r in res if r["cond"] == cond])
        Fo = np.array([sum(h["follow"] for h in r["hist"]) for r in res if r["cond"] == cond])
        print(f"{cond:　<8} 試験 10日 {H[:, 9].mean():.2f} / 30日 {H[:, -1].mean():.2f}±{H[:, -1].std():.2f}"
              f"  まちがい {W[:, -1].mean():.2f}  深い答え {D[:, -1].mean():.2f}"
              f"  暮らし重み {Lf[:, -1].mean():.2f}  見えない理由 {Hd[:, -1].mean():.2f}"
              f"  質問 1-5日 {Q[:, :5].mean():.1f} / 26-30日 {Q[:, -5:].mean():.1f}  続けて {Fo.mean():.1f}")
    os.makedirs(os.path.dirname(os.path.join(root, a.out)), exist_ok=True)
    json.dump(dict(events=world.events, hidden=world.hidden.tolist(), results=res),
              open(os.path.join(root, a.out), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
