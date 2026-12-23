"""人間に近い1日の生活を何日も続けて、時間とともに話し方・理解・感情が育つかを見る。

4体（ノヴァ・ニア・シェエ・ネオ）に H11〜H16 の仕組みを全部入れたまま、1日50ターンを繰り返す。

条件
  life    朝ごはん・学校・放課後・夕ごはん・夜の生活をして、体の状態（おなか・疲れ・さみしさ）
          と実験の成功・失敗から快・不快が生まれる（brain/core/life.py）
  nolife  これまでと同じ。出来事は経験ファイルからでたらめに選ぶ。体の状態はない

毎日の終わりに、全員の状態をまるごと保存する（results/life/<条件>_seed<s>/state.pkl）。
途中で止まっても、同じコマンドでその日の続きから再開する。

日ごとに測るもの
  文らしさ・接続語・接続語の種類の多さ・伝わった度合い・返事の噛み合い（偶然との差）・
  意味の一致・話し方の個性・実験の成功率・
  気持ちの言葉が本当の状態と合っているか（明るい言葉を言ったときの機嫌 − 暗い言葉を言ったときの機嫌）

    python experiments/life_days.py --cond life --seed 0 --days 30
"""

from __future__ import annotations

import argparse
import json
import pickle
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
from brain.core.life import NEGATIVE, POSITIVE, Life, phase_of  # noqa: E402
from curiosity import cooccur, load_episodes, mesh_world, row_cos  # noqa: E402
from dialogue import NAMES, load_concepts, speech_personality  # noqa: E402
from h11_16 import FULL  # noqa: E402

DAY = 50


class SchoolLibrary:
    """図書館は学校の時間だけ開く（life）。nolife ではいつでも開いている。"""

    def __init__(self, lib: Library, life: bool) -> None:
        self.lib, self.life = lib, life

    def visit(self, agents, t: int) -> None:
        if not self.life or phase_of(t) == "学校":
            self.lib.visit(agents, t)


def day_metrics(log: list[Turn], agents: list[Agent], concepts, co, rng) -> dict:
    cset = set(concepts)
    says = [t for t in log if t.kind == "say" and t.words]
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
    func = lambda w: w not in cset and w != "？"  # noqa: E731
    conn = [w for t in says for w in t.text if w in CONNECTIVES]
    kinds = {c: conn.count(c) for c in set(conn)}
    p = np.array(list(kinds.values()), dtype=float)
    ent = float(-(p / p.sum() * np.log2(p / p.sum())).sum()) if p.size else 0.0
    pos = [t.mood for t in says if t.mood is not None and set(t.words) & POSITIVE]
    neg = [t.mood for t in says if t.mood is not None and set(t.words) & NEGATIVE]
    return {
        "grammar": mean([any(func(w) for w in t.text) for t in says]),
        "connective": mean([any(w in CONNECTIVES for w in t.text) for t in says]),
        "conn_kinds": kinds, "conn_entropy": ent,
        "understood": mean([t.understood for t in log if t.understood is not None]),
        "silence": mean([not t.words for t in log if t.kind == "say"]),
        "mesh": mesh_world(log, concepts, co, rng),
        "mesh_chance": float(np.mean([mesh_world(log, concepts, co, rng, True) for _ in range(10)])),
        "emotion_gap": (mean(pos) - mean(neg)) if (pos and neg) else None,
        "n_pos": len(pos), "n_neg": len(neg),
        "agree": float(np.mean([row_cos(a.th.concept_assoc(), b.th.concept_assoc())
                                for a, b in combinations(agents, 2)])),
        "mood": {a.name: float(a.mood) for a in agents},
        "n_ask": sum(1 for t in log if t.kind == "ask"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="life", choices=["life", "nolife"])
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--set", default="life", help="記録をまとめるフォルダ名（results/<set>/）")
    args = ap.parse_args()
    concepts = load_concepts()
    episodes = load_episodes()
    co = cooccur(concepts, episodes)
    books = load_library(ROOT / "data" / "library")
    s, n = args.seed, args.agents
    out = ROOT / "results" / args.set / f"{args.cond}_seed{s}"
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "state.pkl"
    if ck.exists():
        st = pickle.loads(ck.read_bytes())
        print(f"{st['day']}日目まで保存されていたので、続きから始めます", flush=True)
    else:
        cfg = AgentConfig(**FULL)
        agents = [Agent(NAMES[k], concepts, 100 * s + 1 + k, cfg) for k in range(n)]
        st = {"day": 0, "agents": agents, "life": Life(agents, seed=s, enabled=args.cond == "life"),
              "lib": Library(books, mode="free", seed=s),
              "rngs": [np.random.default_rng(1000 * s + 7 + k) for k in range(n)],
              "night_rng": np.random.default_rng(s + 99), "days": [], "all_log": []}
    agents, life = st["agents"], st["life"]
    lib = SchoolLibrary(st["lib"], args.cond == "life")
    t0 = time.time()

    def world_random(who: int, t: int) -> list[str]:
        if t % 2:
            return []
        return episodes[st["rngs"][who].integers(len(episodes))]

    while st["day"] < args.days:
        d = st["day"] + 1
        life.new_day(d)
        world = life.world if args.cond == "life" else world_random
        log = group_converse(agents, DAY, world=world, world_every=1, library=lib,
                             on_turn=life.on_turn, seed=1000 * s + d)
        refl = {}
        for ag in agents:
            r = ag.night(log, st["night_rng"])
            refl[ag.name] = r
        life.sleep()
        m = day_metrics(log, agents, concepts, co, np.random.default_rng(d))
        if args.cond == "life":
            res = [ok for (dd, _, ok) in life.exp_result if dd == d]
            m["experiment_ok"] = float(np.mean(res)) if res else None
        m["day"] = d
        m["read"] = {a.name: int(sum(a.reading.values())) for a in agents}
        m["examples"] = [f"{t.speaker}「{' '.join(t.text or [])}」" for t in log if t.kind == "say" and t.words][-6:]
        m["reflections"] = {k: [[" ".join(h), " ".join(mm)] for h, mm in v[:3]] for k, v in refl.items()}
        st["days"].append(m)
        st["all_log"] += [[d, t.speaker, t.words, t.kind, t.text, t.addressee, t.understood, t.mood] for t in log]
        st["day"] = d
        if d % 5 == 0 or d == args.days:
            sp = {f"{a.name}-{b.name}": speech_personality(
                [Turn(r[1], r[2], kind=r[3], text=r[4]) for r in st["all_log"] if r[0] > d - 5],
                [a.name, b.name])["index"] for a, b in combinations(agents, 2)}
            m["speech_index"] = sp
        tmp = ck.with_suffix(".tmp")   # 書き込み中に止まっても、前の日の保存が壊れないようにする
        tmp.write_bytes(pickle.dumps(st))
        tmp.replace(ck)
        (out / "days.json").write_text(json.dumps(st["days"], ensure_ascii=False, indent=1), encoding="utf-8")
        e = m["emotion_gap"]
        print(f"[{time.time() - t0:7.0f}s] {d}日目  文 {m['grammar']:.2f} 接続語 {m['connective']:.2f}"
              f"（{len(m['conn_kinds'])}種） 伝わった {m['understood']:.2f} 噛み合い {m['mesh'] - m['mesh_chance']:+.2f}"
              f" 一致 {m['agree']:.3f} 気持ち {'-' if e is None else f'{e:+.3f}'}"
              f" 実験 {m.get('experiment_ok')}  例：{m['examples'][-1] if m['examples'] else ''}", flush=True)


if __name__ == "__main__":
    main()
