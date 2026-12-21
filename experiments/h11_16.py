"""H11〜H16 の検証：6つの仕組みを全部入れた4体と、1つずつ外した4体を比べる。

土台は H10 の「自由に読める図書館」の4体（注意＋好奇心＋聞き返し＋言語野）に、
生まれつきの快・不快（H8）を足したもの。そこに次の6つを入れる。

  H11 two      最初の考えを作業記憶に残したまま2つ目の考えを待ち、接続語でつなぐ。
               どの接続語を使うかは、本や会話で接続語が出てきたときの前後の考えの関係から選ぶ
  H12 reward   相手に伝わった言い方を強め、伝わらなかった言い方を弱める。
               聞き手は、知っている言い方の文ほど強く注意を向けられる
  H13 frames   文の型（X は X で X など）をまとまりで覚え、型に言葉を当てはめて話す
  H14 partner  好き嫌いで話しかける相手を選ぶ。話しかけられた相手だけがしっかり聞く
  H15 night    50ターンごとに夜が来て、各自がその日の会話を思い返し、
               相手が何を伝えていたのかを考える（ひとりの時間）
  H16 mood     機嫌がいつもより良いと好きな話題に寄り、悪いと好き嫌いが薄れる

条件  full（全部）/ no1〜no6（H11〜H16 のうち1つだけ外す）

    python experiments/h11_16.py --seed 0 --cond full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from brain.core.dialogue import Agent, AgentConfig, Turn, group_converse  # noqa: E402
from brain.core.language import CONNECTIVES, load_library, split_clauses  # noqa: E402
from brain.core.library import Library  # noqa: E402
from curiosity import cooccur, load_episodes, mesh_world, row_cos  # noqa: E402
from dialogue import NAMES, load_concepts, speech_personality  # noqa: E402

FULL = dict(attend_mv=8.0, curious=True, ask=True, grammar=True, value=True,
            two_thoughts=True, reward_grammar=True, parse=True, frames=True,
            choose_partner=True, night=True, mood_mod=True)
OFF = {
    "no1": dict(two_thoughts=False),
    "no2": dict(reward_grammar=False, parse=False),
    "no3": dict(frames=False),
    "no4": dict(choose_partner=False),
    "no5": dict(night=False),
    "no6": dict(mood_mod=False),
}
CONDS = ["full", *OFF]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="full", choices=CONDS)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--turns", type=int, default=250)
    ap.add_argument("--day", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    concepts = load_concepts()
    cset = set(concepts)
    episodes = load_episodes()
    co = cooccur(concepts, episodes)
    books = load_library(ROOT / "data" / "library")
    s, n = args.seed, args.agents
    cfg = AgentConfig(**{**FULL, **OFF.get(args.cond, {})})
    agents = [Agent(NAMES[k], concepts, 100 * s + 1 + k, cfg) for k in range(n)]
    rngs = [np.random.default_rng(1000 * s + 7 + k) for k in range(n)]

    def world(who: int, i: int) -> list[str]:
        return episodes[rngs[who].integers(len(episodes))]

    lib = Library(books, mode="free", seed=s)
    t0 = time.time()
    nights = []

    def on_turn(i: int, t: Turn) -> None:
        if (i + 1) % 25 == 0:
            to = f"→{t.addressee}" if t.addressee else ""
            print(f"[{time.time() - t0:7.1f}s] {i + 1} ターン  例：{t.speaker}{to}「{' '.join(t.text or [])}」", flush=True)

    def on_night(d: int, ag: Agent, refl) -> None:
        nights.append({"day": d, "agent": ag.name, "items": refl})
        if refl:
            h, m = refl[0]
            print(f"  {d}日目の夜 {ag.name}：「{' '.join(h)}」→ {' '.join(m) or '（何も浮かばない）'}", flush=True)

    log = group_converse(agents, args.turns, on_turn=on_turn, world=world, library=lib,
                         day_len=args.day, on_night=on_night, seed=s)

    # ---- 集計 ----------------------------------------------------------------
    q = len(log) // 3
    last = log[-q:]
    says = [t for t in last if t.kind == "say" and t.words]
    func = lambda w: w not in cset and w != "？"  # noqa: E731
    mean = lambda xs: float(np.mean(xs)) if xs else 0.0  # noqa: E731
    # 文の形が本にある型と同じか（節ごと）
    book_frames = set()
    for ss in books.values():
        for st in ss:
            for cl in split_clauses(st)[0]:
                book_frames.add(tuple("X" if w in cset else w for w in cl))
    clauses = [cl for t in says for cl in split_clauses(t.text)[0] if sum(w in cset for w in cl) >= 2]
    frame_ok = mean([tuple("X" if w in cset else w for w in cl) in book_frames for cl in clauses])
    # 接続語：どの関係のときにどれを使ったか
    conn_use: dict[str, int] = {}
    for t in says:
        for w in t.text:
            if w in CONNECTIVES:
                conn_use[w] = conn_use.get(w, 0) + 1
    # 相手選び：誰が誰に話しかけたか
    names = [a.name for a in agents]
    talk = np.zeros((n, n), dtype=int)
    for t in log:
        if t.addressee:
            talk[names.index(t.speaker), names.index(t.addressee)] += 1
    sp = {f"{a.name}-{b.name}": speech_personality(log, [a.name, b.name])["index"]
          for a, b in combinations(agents, 2)}
    agree = {f"{a.name}-{b.name}": row_cos(a.th.concept_assoc(), b.th.concept_assoc())
             for a, b in combinations(agents, 2)}
    # 機嫌が言葉から読み取れるか：話したときの機嫌と、話した言葉の好き嫌いの相関（個体ごと）
    mood_read = {}
    for ag in agents:
        xs = [(t.mood, t.liking) for t in log[len(log) // 5:] if t.speaker == ag.name and t.mood is not None]
        if len(xs) > 10:
            a_, b_ = np.array(xs).T
            mood_read[ag.name] = float(np.corrcoef(a_, b_)[0, 1]) if a_.std() > 0 and b_.std() > 0 else 0.0
    rng = np.random.default_rng(s)
    res = {
        "seed": s, "cond": args.cond, "agents": names, "turns": args.turns,
        "grammar_rate": mean([any(func(w) for w in t.text) for t in says]),
        "connective_rate": mean([any(w in CONNECTIVES for w in t.text) for t in says]),
        "two_clause_rate": mean([len(split_clauses(t.text)[0]) >= 2 or len(t.words) > 4 for t in says]),
        "frame_ok": frame_ok, "n_clauses": len(clauses), "conn_use": conn_use,
        "understood_last": mean([t.understood for t in last if t.understood is not None]),
        "silence_last": mean([not t.words for t in last if t.kind == "say"]),
        "talk": talk.tolist(), "speech_index": sp, "agree": agree, "mood_read": mood_read,
        "mesh_world_last": mesh_world(last, concepts, co, rng),
        "mesh_world_last_shuffled": float(np.mean([mesh_world(last, concepts, co, rng, True) for _ in range(20)])),
        "n_ask": sum(1 for t in log if t.kind == "ask"),
        "like_person": {a.name: a.like_person for a in agents},
        "conn_feat": {a.name: {c: [list(v[0] / v[1]), v[1]] for c, v in a.conn_feat.items() if v[1] > 0} for a in agents},
        "n_frames": {a.name: len(a.lang.frames) for a in agents},
        "read": {a.name: int(sum(a.reading.values())) for a in agents},
        "nights": nights,
        "log": [[t.speaker, t.words, t.kind, t.text, t.addressee, t.understood, t.mood, t.liking] for t in log],
        "sec": time.time() - t0,
    }
    out = Path(args.out or ROOT / "results" / "h11_16" / f"{args.cond}_seed{s}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"文らしさ {res['grammar_rate']:.2f}  接続語 {res['connective_rate']:.2f}  型OK {frame_ok:.2f}"
          f"  伝わった {res['understood_last']:.2f}  個性 {np.mean(list(sp.values())):.2f}"
          f"  機嫌の読み取り {mood_read}  会話相手 {talk.tolist()}")
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
