"""H8 の検証：白紙の2体が会話をくり返すと、人格（個性）や感情は生まれるか。

2体は同じ設計・同じ白紙（連想の結合が全部0）から始める。違うのは乱数の種
（神経のゆらぎ）だけ。一卵性双生児のような条件。

条件
  solo    ひとりごとだけで育つ（相手なし）
  talk    2体で会話する
  talk_v  2体で会話する＋生まれつきの快・不快（わかってもらえたら快）
  alone   会話＋ひとりの時間（2ターンごとに、2体とも1回ずつひとりで考える）
  alone_v alone＋快不快
  tape_v  talk_v の録音のノヴァの声を、3体目のルカが聞かされる
          （言葉は届くが、相手は応えてくれない）

個体の名前：1体目ノヴァ、2体目ニア、3体目ルカ（以降 NAMES の順）。

測るもの
  ・結合の似かた     2体の連想の結合（概念×概念）のコサイン類似度
  ・個性の指数       ひとりで60秒考えさせたときの「舞台に上がった概念の分布」の
                    ちがい（JS距離）を、2体の間 ÷ 同じ個体を2回測った間 で割った値。
                    1より大きいほど「その個体らしさ」がある。
  ・噛み合い         返事に、相手の言葉かそれと結びついた言葉が入っていた割合
  ・好き嫌い・機嫌   talk_v / tape_v のみ

    python experiments/dialogue.py --seed 0               # 本番（600ターン）
    python experiments/dialogue.py --seed 0 --turns 60    # 動作確認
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
from brain.core.dialogue import Agent, AgentConfig, Turn, converse, listen_to_tape, solo  # noqa: E402


# 個体の名前。1体目・2体目がノヴァとニア。3体目以降は順に使う。
NAMES = ["ノヴァ", "ニア", "ルカ", "ミオ", "ソラ", "リト", "ハル", "ユメ"]


def load_concepts() -> list[str]:
    lines = (ROOT / "data" / "experiences.txt").read_text(encoding="utf-8").splitlines()
    return sorted({w for l in lines if l.strip() and not l.startswith("#") for w in l.split()})


def assoc_cos(a: Agent, b: Agent) -> float:
    A, B = a.th.concept_assoc(), b.th.concept_assoc()
    m = ~np.eye(A.shape[0], dtype=bool)
    x, y = A[m], B[m]
    if not x.any() or not y.any():
        return 0.0
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def occupancy(ag: Agent, ms: int) -> np.ndarray:
    """ひとりで ms ミリ秒考えさせ、各概念が舞台に上がっていた時間の割合を返す。"""
    th = ag.th
    th.reset_activity()
    bias = ag._bias()
    r = th.run(ms, ext_fn=(lambda t: bias) if not np.isscalar(bias) else None)
    on = (r["g_hz"] >= 40.0).mean(axis=0)
    th.reset_activity()
    return on


def js(p: np.ndarray, q: np.ndarray) -> float:
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = (p + q) / 2

    def kl(x, y):
        k = x > 0
        return float((x[k] * np.log2(x[k] / y[k])).sum())

    return float(np.sqrt(max((kl(p, m) + kl(q, m)) / 2, 0.0)))


def personality(agents: dict[str, Agent], ms: int) -> dict:
    """各個体を2回ずつ（ちがうゆらぎで）測り、2体の間と1体の中のちがいを比べる。"""
    occ = {k: [occupancy(a, ms), occupancy(a, ms)] for k, a in agents.items()}
    names = list(agents)
    within = {k: js(*occ[k]) for k in names}
    between = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            between[f"{x}-{y}"] = float(np.mean([js(p, q) for p in occ[x] for q in occ[y]]))
    w = float(np.mean(list(within.values())))
    concepts = agents[names[0]].th.concepts
    fav = {k: [concepts[j] for j in np.argsort(-(occ[k][0] + occ[k][1]))[:5]] for k in names}
    spread = {k: int(((occ[k][0] + occ[k][1]) > 0).sum()) for k in names}
    return {"within": within, "between": between,
            "index": {p: (b / w if w > 0 else None) for p, b in between.items()},
            "favorites": fav, "n_concepts_used": spread,
            "occ": {k: [o.tolist() for o in occ[k]] for k in names}}


def mesh_rate(log: list[Turn], lo: int, hi: int) -> float:
    xs = [t.understood for t in log[lo:hi] if t.understood is not None]
    return float(np.mean(xs)) if xs else 0.0


def silence_rate(log: list[Turn], lo: int, hi: int) -> float:
    xs = log[lo:hi]
    return float(np.mean([not t.words for t in xs])) if xs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--turns", type=int, default=600)
    ap.add_argument("--test-ms", type=int, default=60000)
    ap.add_argument("--checkpoint", type=int, default=50)
    ap.add_argument("--conds", default="solo,talk,alone,talk_v,alone_v,tape_v")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    concepts = load_concepts()
    T, s = args.turns, args.seed
    seeds = (100 * s + 1, 100 * s + 2, 100 * s + 3)
    out: dict = {"seed": s, "turns": T, "test_ms": args.test_ms, "conds": {}}
    t0 = time.time()

    def stamp(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    tapes: dict[str, list[Turn]] = {}
    for cond in args.conds.split(","):
        value = cond.endswith("_v")
        cfg = AgentConfig(value=value)
        A = Agent(NAMES[0], concepts, seeds[0], cfg)
        B = Agent(NAMES[1], concepts, seeds[1], cfg)
        curve = []
        buf: list[Turn] = []

        def check(i: int, t: Turn, pair=(A, B)) -> None:
            buf.append(t)
            if (i + 1) % args.checkpoint == 0:
                curve.append({"turn": i + 1, "cos": assoc_cos(*pair),
                              "silence": float(np.mean([not x.words for x in buf[-args.checkpoint:]])),
                              "mood": [p.mood for p in pair]})

        if cond == "solo":
            la = solo(A, T)
            lb = solo(B, T)
            log = la + lb
            curve.append({"turn": T, "cos": assoc_cos(A, B)})
            agents = {A.name: A, B.name: B}
        elif cond in ("talk", "talk_v", "alone", "alone_v"):
            log = converse(A, B, T, on_turn=check, alone_every=2 if cond.startswith("alone") else 0)
            agents = {A.name: A, B.name: B}
            tapes[cond] = log
        elif cond == "tape_v":
            src = tapes.get("talk_v")
            if src is None:
                raise SystemExit("tape_v は talk_v のあとに実行してください")
            # 録音のノヴァの声を、新しい個体ルカが聞く。ニアの席に座るが、
            # 何を言ってもノヴァには届かない。（ニアと同じ種にすると、聞く言葉も
            # ゆらぎも同じなのでニアとまったく同じ育ち方になってしまう＝第1版の失敗）
            C = Agent(NAMES[2], concepts, seeds[2], cfg)
            log = listen_to_tape(C, src, on_turn=None)
            A_ref = out["conds"]["talk_v"]["_agentA"]
            curve.append({"turn": T, "cos": assoc_cos(A_ref, C)})
            agents = {A_ref.name: A_ref, C.name: C}
        else:
            raise SystemExit(f"知らない条件: {cond}")
        stamp(f"{cond}: 会話 {T} ターン終了")

        pers = personality(agents, args.test_ms)
        stamp(f"{cond}: 個性テスト終了 index={pers['index']}")
        q = max(T // 6, 1)
        res = {
            "cos_curve": curve,
            "personality": pers,
            "silence_first": silence_rate(log, 0, q),
            "silence_last": silence_rate(log, len(log) - q, len(log)),
            "mesh_first": mesh_rate(log, 0, q),
            "mesh_last": mesh_rate(log, len(log) - q, len(log)),
            "sample_first": [[t.speaker, t.words] for t in log[:16]],
            "sample_last": [[t.speaker, t.words] for t in log[-16:]],
        }
        for k, ag in agents.items():
            if ag.cfg.value:
                top = np.argsort(-ag.like)
                res.setdefault("like", {})[k] = {
                    "top": [[concepts[j], float(ag.like[j])] for j in top[:6]],
                    "bottom": [[concepts[j], float(ag.like[j])] for j in top[::-1][:6]],
                    "vec": ag.like.tolist(),
                    "mood_log": ag.mood_log,
                }
        if "like" in res and len(res["like"]) == 2:
            v = [np.array(x["vec"]) for x in res["like"].values()]
            res["like_corr"] = float(np.corrcoef(*v)[0, 1]) if all(x.std() > 0 for x in v) else None
        out["conds"][cond] = res
        if cond == "talk_v":
            out["conds"][cond]["_agentA"] = A
        stamp(f"{cond}: 結合の似かた {curve[-1]['cos']:.3f}  噛み合い {res['mesh_first']:.2f}→{res['mesh_last']:.2f}"
              f"  だまる {res['silence_first']:.2f}→{res['silence_last']:.2f}")

    for r in out["conds"].values():
        r.pop("_agentA", None)
    path = Path(args.out or ROOT / "results" / f"dialogue_seed{s}.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    stamp(f"保存: {path}")


if __name__ == "__main__":
    main()
