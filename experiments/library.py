"""H10 の検証：本の図書館と言語野で、話し方は文らしくなるか。読んだ本の違いで個性は分かれるか。

4体（ノヴァ・ニア・シェエ・ネオ）が、H9 の「注意＋好奇心＋聞き返し」に言語野（助詞・接続語）を
足した状態で会話する。外の世界の経験はそれぞれ別（H8 の talk_wp と同じ）。

条件
  none  図書館なし（助詞・接続語を見聞きする機会がない）
  free  図書館あり。読むか読まないか、どの本かは各自の好奇心と興味で決める
  same  図書館あり。全員が同じ時に同じ本の同じ文を読む（読む量は free とほぼ同じ）

測るもの
  ・文らしさ      最後の1/3のひと言のうち、助詞か接続語が1つ以上入った割合
  ・正しさ        助詞・接続語を含む2語の並びのうち、図書館の本に実際に出てくる並びの割合
  ・本の影響      各個体が話した中身の言葉のうち、自分がいちばん読んだ本の言葉の割合 −
                  ほかの個体が話した中で同じ本の言葉の割合（0より大きいほど、読んだ本が話に出る）
  ・話し方の個性・噛み合い  H8・H9 と同じ

    python experiments/library.py --seed 0 --cond free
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
from brain.core.language import CONNECTIVES, load_library  # noqa: E402
from brain.core.library import Library  # noqa: E402
from curiosity import cooccur, load_episodes, mesh_world  # noqa: E402
from dialogue import NAMES, load_concepts, speech_personality  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="free", choices=["none", "free", "same"])
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--turns", type=int, default=250)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    concepts = load_concepts()
    cset = set(concepts)
    episodes = load_episodes()
    co = cooccur(concepts, episodes)
    books = load_library(ROOT / "data" / "library")
    s, n = args.seed, args.agents
    cfg = AgentConfig(attend_mv=8.0, curious=True, ask=True, grammar=True)
    agents = [Agent(NAMES[k], concepts, 100 * s + 1 + k, cfg) for k in range(n)]
    rngs = [np.random.default_rng(1000 * s + 7 + k) for k in range(n)]

    def world(who: int, i: int) -> list[str]:
        return episodes[rngs[who].integers(len(episodes))]

    lib = None if args.cond == "none" else Library(books, mode=args.cond, same_rate=0.6, seed=s)
    t0 = time.time()

    def on_turn(i: int, t: Turn) -> None:
        if (i + 1) % 50 == 0:
            print(f"[{time.time() - t0:7.1f}s] {i + 1} ターン  例：{t.speaker}「{' '.join(t.text or [])}」", flush=True)

    log = group_converse(agents, args.turns, on_turn=on_turn, world=world, library=lib)

    # ---- 集計 ----------------------------------------------------------------
    q = len(log) // 3
    says = [t for t in log[-q:] if t.kind == "say" and t.words]
    func = lambda w: w not in cset and w != "？"  # noqa: E731
    gram_rate = float(np.mean([any(func(w) for w in t.text) for t in says])) if says else 0.0
    conn_rate = float(np.mean([any(w in CONNECTIVES for w in t.text) for t in says])) if says else 0.0
    func_per = float(np.mean([sum(func(w) for w in t.text) for t in says])) if says else 0.0
    corpus = {(a, b) for ss in books.values() for st in ss for a, b in zip(st, st[1:])}
    fb = [(a, b) for t in says for a, b in zip(t.text, t.text[1:]) if func(a) or func(b)]
    correct = float(np.mean([p in corpus for p in fb])) if fb else None
    per_agent = {}
    for ag in agents:
        mine = [t for t in log[-q:] if t.kind == "say" and t.words and t.speaker == ag.name]
        per_agent[ag.name] = {
            "read": dict(ag.reading), "n_read": int(sum(ag.reading.values())),
            "grammar_rate": float(np.mean([any(func(w) for w in t.text) for t in mine])) if mine else 0.0,
        }
    # 読んだ本が話に出るか
    book_words = {tt: {w for st in ss for w in st if w in cset} for tt, ss in books.items()}
    influence = {}
    half = log[len(log) // 2:]
    for ag in agents:
        if not ag.reading:
            continue
        top = max(ag.reading, key=ag.reading.get)
        bw = book_words[top]
        own = [w for t in half if t.speaker == ag.name and t.kind == "say" for w in t.words]
        oth = [w for t in half if t.speaker != ag.name and t.kind == "say" for w in t.words]
        if own and oth:
            influence[ag.name] = {"book": top,
                                  "own": float(np.mean([w in bw for w in own])),
                                  "others": float(np.mean([w in bw for w in oth]))}
    sp = {f"{a.name}-{b.name}": speech_personality(log, [a.name, b.name])["index"]
          for a, b in combinations(agents, 2)}
    rng = np.random.default_rng(s)
    res = {
        "seed": s, "cond": args.cond, "agents": [a.name for a in agents], "turns": args.turns,
        "grammar_rate": gram_rate, "connective_rate": conn_rate, "func_per_utt": func_per,
        "correct_bigram": correct, "per_agent": per_agent, "influence": influence,
        "speech_index": sp,
        "mesh_world_last": mesh_world(log[-q:], concepts, co, rng),
        "mesh_world_last_shuffled": float(np.mean([mesh_world(log[-q:], concepts, co, rng, True) for _ in range(20)])),
        "n_ask": sum(1 for t in log if t.kind == "ask"),
        "reading_log": lib.log if lib else [],
        "log": [[t.speaker, t.words, t.kind, t.text] for t in log],
        "sec": time.time() - t0,
    }
    out = Path(args.out or ROOT / "results" / "library" / f"{args.cond}_seed{s}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"文らしさ {gram_rate:.2f}  接続語 {conn_rate:.2f}  正しさ {correct}  個性 {np.mean(list(sp.values())):.2f}"
          f"  読んだ文 {[(k, v['n_read']) for k, v in per_agent.items()]}  本の影響 {influence}")
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
