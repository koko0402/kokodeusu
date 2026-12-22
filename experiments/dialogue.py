"""H8 の検証：白紙の2体が会話をくり返すと、人格（個性）や感情は生まれるか。

2体は同じ設計・同じ白紙（連想の結合が全部0）から始める。違うのは乱数の種
（神経のゆらぎ）だけ。一卵性双生児のような条件。

条件
  solo    ひとりごとだけで育つ（相手なし）
  talk    2体で会話する
  talk_v  2体で会話する＋生まれつきの快・不快（わかってもらえたら快）
  第2版（外の世界つき。2ターンごとに data/experiences.txt から1つ出来事を経験する）
  solo_wp    ひとり＋それぞれ別の経験
  talk_ws    会話＋2体で同じ経験
  talk_wp    会話＋それぞれ別の経験（同じ家で育つきょうだいに近い）
  talk_wp_v  talk_wp＋快不快
  tape_v  talk_v の録音のノヴァの声を、3体目のシェエが聞かされる
          （言葉は届くが、相手は応えてくれない）

個体の名前：1体目ノヴァ、2体目ニア、3体目シェエ、4体目ネオ（以降 NAMES の順）。

測るもの
  ・結合の似かた     2体の連想の結合（概念×概念）のコサイン類似度
  ・話し方の個性     後半の自分のひと言に出た言葉の分布のちがい（JS距離）を、
                    2体の間 ÷ 同じ個体の中（ひと言を交互に2分割）で割った値。
                    1より大きいほど「その個体らしさ」がある。
                    （--test-ms を指定すると、ひとりで考えさせたときの舞台の分布でも測る。
                    ただし学習が進むと1回の測定が1つの話題に張りつき、測りなおしの差が
                    最大値1になって指数が使えなかったので、既定ではしない）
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
NAMES = ["ノヴァ", "ニア", "シェエ", "ネオ", "ルカ", "ミオ", "ソラ", "リト", "ハル", "ユメ"]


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


def speech_personality(log: list[Turn], names: list[str], n_last: int = 62) -> dict:
    """会話の中での話し方の個性。

    その個体が話した最後の n_last ターンに出た言葉の頻度を数える（ひとりと会話で
    標本の数をそろえるため、ターン数で切る。250ターンの会話なら各自の後半にあたる）。
    自分のひと言を交互に2つに分けて「同じ個体の中のぶれ」を、
    2体の間で「個体どうしの差」を、どちらも JS 距離で測る。
    指数 = 個体どうしの差 ÷ 同じ個体の中のぶれ。1より大きいほど、
    「この言い方はノヴァらしい／ニアらしい」と言える。
    """
    vocab: dict[str, int] = {}
    halves: dict[str, list[np.ndarray]] = {}
    own: dict[str, list[list[str]]] = {}
    for n in names:
        turns = [t for t in log if t.speaker == n]   # その個体が話したターン（黙った回も含む）
        own[n] = [t.words for t in turns[-n_last:] if t.words]
    for ws in own.values():
        for w in ws:
            for x in w:
                vocab.setdefault(x, len(vocab))
    for n, ws in own.items():
        h = [np.zeros(len(vocab)) + 1e-9, np.zeros(len(vocab)) + 1e-9]
        for j, w in enumerate(ws):
            for x in w:
                h[j % 2][vocab[x]] += 1
        halves[n] = h
    within = {n: js(*halves[n]) for n in names}
    a, b = names
    between = float(np.mean([js(p, q) for p in halves[a] for q in halves[b]]))
    w = float(np.mean(list(within.values())))
    distinct = {n: len({" ".join(x) for x in own[n]}) for n in names}
    return {"within": within, "between": between, "index": between / w if w > 0 else None,
            "n_utter": {n: len(own[n]) for n in names}, "n_distinct": distinct}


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
    ap.add_argument("--test-ms", type=int, default=0)  # >0 でひとりで考えさせる個性テストも行う
    ap.add_argument("--checkpoint", type=int, default=50)
    ap.add_argument("--conds", default="solo_wp,talk_ws,talk_wp,talk_wp_v")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    concepts = load_concepts()
    T, s = args.turns, args.seed
    seeds = (100 * s + 1, 100 * s + 2, 100 * s + 3)
    out: dict = {"seed": s, "turns": T, "test_ms": args.test_ms, "conds": {}}
    t0 = time.time()

    def stamp(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    lines = (ROOT / "data" / "experiences.txt").read_text(encoding="utf-8").splitlines()
    episodes = [l.split() for l in lines if l.strip() and not l.startswith("#")]

    def make_world(kind: str):
        """外の世界。shared＝2体が同じ出来事を経験、private＝それぞれ別に選ぶ。"""
        rngs = [np.random.default_rng(1000 * s + 7), np.random.default_rng(1000 * s + 8)]
        last: list[list[str]] = [[]]

        def world(who: int, i: int) -> list[str]:
            if kind == "shared" and who == 1:
                return last[0]
            e = episodes[rngs[0 if kind == "shared" else who].integers(len(episodes))]
            last[0] = e
            return e
        return world

    tapes: dict[str, list[Turn]] = {}
    for cond in args.conds.split(","):
        value = cond.endswith("_v")
        world = None
        if "_ws" in cond:
            world = make_world("shared")
        elif "_wp" in cond:
            world = make_world("private")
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

        if cond.startswith("solo"):
            if world is not None:
                wa, wb = world, make_world("private")
                la = solo(A, T, world=wa)
                lb = solo(B, T, world=lambda who, i: wb(1, i))
            else:
                la = solo(A, T)
                lb = solo(B, T)
            log = la + lb
            curve.append({"turn": T, "cos": assoc_cos(A, B)})
            agents = {A.name: A, B.name: B}
        elif cond.startswith("talk"):
            log = converse(A, B, T, on_turn=check, world=world)
            agents = {A.name: A, B.name: B}
            tapes[cond] = log
        elif cond == "tape_v":
            src = tapes.get("talk_v")
            if src is None:
                raise SystemExit("tape_v は talk_v のあとに実行してください")
            # 録音のノヴァの声を、新しい個体シェエが聞く。ニアの席に座るが、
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

        names = list(agents)
        sp = speech_personality(log, names)
        pers = personality(agents, args.test_ms) if args.test_ms > 0 else None
        stamp(f"{cond}: 話し方の個性 index={sp['index']}")
        q = max(T // 6, 1)
        res = {
            "cos_curve": curve,
            "personality": pers,
            "speech": sp,
            "log": [[t.speaker, t.words, t.understood] for t in log],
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
    tag = args.conds.replace(",", "+")
    path = Path(args.out or ROOT / "results" / f"dialogue_seed{s}_{tag}.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    stamp(f"保存: {path}")


if __name__ == "__main__":
    main()
