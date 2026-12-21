"""H9 の検証：相手の言葉を理解しようとする「知的好奇心」で、会話は噛み合うようになるか。

H8（experiments/dialogue.py）では、会話の噛み合い（返事が相手の話とつながる割合）が
最大でも2割弱だった。聞いた言葉が次の考えにほとんど残らないのが原因と考え、
次の3つを足して比べる。

  注意     返事を考える最初の 0.4 秒、聞いた言葉を作業記憶として皮質で弱く鳴らす。
           ただし聞いた言葉そのものは口に出さず、そこから思い浮かんだ言葉を言う。
  好奇心   聞いた言葉が自分の連想からどれだけ予想外かを測り、予想外なほど強く覚える
           （予測誤差で学習率を 0.4〜1.6 倍に変える）。
  聞き返し 自分にとってなじみの薄い言葉が来たら、次の番でその言葉だけを聞き返す。
           聞かれた相手はその言葉を思い浮かべながら答え、聞いた側は答えを強めに覚える。

条件（どれも「会話＋それぞれ別の外の経験」。H8 の talk_wp と同じ土台）
  base     H8 と同じ
  attend   ＋注意
  curious  ＋注意＋好奇心＋聞き返し
--agents 4 で、ノヴァ・ニア・シェエ・ネオの4体が順番に話すグループ会話になる。

測るもの
  ・噛み合い（世界基準） 返事のうち相手が言っていない言葉が、相手の言葉と同じ出来事に
                       出てくる（data/experiences.txt で一緒に出る）割合。各個体の結合ではなく
                       世界の側で判定するので、条件によって物差しが変わらない。
                       比較のため、返事を別のターンのひと言と組み替えた値（偶然の水準）も出す。
  ・意味の一致          2体の連想の結合を言葉ごとに比べたコサイン類似度の平均（話が通じる土台）。
  ・意味の正しさ        各個体の言葉ごとの連想と、世界での「一緒に出る」関係との類似度の平均。
  ・話し方の個性        H8 と同じ。
  ・聞き返しの回数と例

    python experiments/curiosity.py --seed 0 --cond curious
    python experiments/curiosity.py --seed 0 --cond curious --agents 4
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
from dialogue import NAMES, assoc_cos, load_concepts, speech_personality  # noqa: E402

CONDS = {
    "base": AgentConfig(),
    "attend": AgentConfig(attend_mv=8.0),
    "curious": AgentConfig(attend_mv=8.0, curious=True, ask=True),
}


def load_episodes() -> list[list[str]]:
    lines = (ROOT / "data" / "experiences.txt").read_text(encoding="utf-8").splitlines()
    return [l.split() for l in lines if l.strip() and not l.startswith("#")]


def cooccur(concepts: list[str], episodes: list[list[str]]) -> np.ndarray:
    idx = {w: i for i, w in enumerate(concepts)}
    co = np.zeros((len(concepts), len(concepts)), dtype=np.float32)
    for e in episodes:
        ids = [idx[w] for w in e]
        for i in ids:
            for j in ids:
                if i != j:
                    co[i, j] += 1
    return co


def mesh_world(log: list[Turn], concepts: list[str], co: np.ndarray, rng, shuffle: bool = False) -> float:
    """返事の新しい言葉が、相手の言葉と世界で一緒に出る割合。"""
    idx = {w: i for i, w in enumerate(concepts)}
    pairs = []
    for p, t in zip(log, log[1:]):
        if p.kind == "say" and t.kind == "say" and p.words and t.words and p.speaker != t.speaker:
            pairs.append((p.words, t.words))
    if not pairs:
        return 0.0
    prevs = [p for p, _ in pairs]
    if shuffle:
        prevs = [prevs[k] for k in rng.permutation(len(prevs))]
    scores = []
    for pw, (_, rw) in zip(prevs, pairs):
        new = [w for w in rw if w not in pw]
        if not new:
            scores.append(0.0)  # オウム返しは「わかった」に数えない
            continue
        hit = [any(co[idx[w], idx[x]] > 0 for x in pw) for w in new]
        scores.append(float(np.mean(hit)))
    return float(np.mean(scores))


def row_cos(A: np.ndarray, B: np.ndarray) -> float:
    A, B = A.copy(), B.copy()
    np.fill_diagonal(A, 0)
    np.fill_diagonal(B, 0)
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    ok = (na > 0) & (nb > 0)
    return float(((A * B).sum(axis=1)[ok] / (na[ok] * nb[ok])).mean()) if ok.any() else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="curious", choices=list(CONDS))
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--turns", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    concepts = load_concepts()
    episodes = load_episodes()
    co = cooccur(concepts, episodes)
    s, n = args.seed, args.agents
    cfg = CONDS[args.cond]
    agents = [Agent(NAMES[k], concepts, 100 * s + 1 + k, cfg) for k in range(n)]
    rngs = [np.random.default_rng(1000 * s + 7 + k) for k in range(n)]

    def world(who: int, i: int) -> list[str]:
        return episodes[rngs[who].integers(len(episodes))]

    t0 = time.time()
    curve = []

    def on_turn(i: int, t: Turn) -> None:
        if (i + 1) % 50 == 0:
            curve.append({"turn": i + 1, "meaning_agree": float(np.mean(
                [row_cos(a.th.concept_assoc(), b.th.concept_assoc()) for a, b in combinations(agents, 2)]))})
            print(f"[{time.time() - t0:7.1f}s] {i + 1} ターン", flush=True)

    log = group_converse(agents, args.turns, on_turn=on_turn, world=world)
    rng = np.random.default_rng(s)
    q = len(log) // 3
    A = {a.name: a.th.concept_assoc() for a in agents}
    sp = {f"{a.name}-{b.name}": speech_personality(log, [a.name, b.name])["index"]
          for a, b in combinations(agents, 2)}
    asks = [(t.speaker, t.words[0]) for t in log if t.kind == "ask"]
    answers = [(p.words[0], t.speaker, t.words) for p, t in zip(log, log[1:]) if p.kind == "ask"]
    res = {
        "seed": s, "cond": args.cond, "agents": [a.name for a in agents], "turns": args.turns,
        "mesh_world_first": mesh_world(log[:q], concepts, co, rng),
        "mesh_world_last": mesh_world(log[-q:], concepts, co, rng),
        "mesh_world_last_shuffled": float(np.mean([mesh_world(log[-q:], concepts, co, rng, True) for _ in range(20)])),
        "meaning_agree": float(np.mean([row_cos(A[a.name], A[b.name]) for a, b in combinations(agents, 2)])),
        "meaning_world": {a.name: row_cos(A[a.name], co) for a in agents},
        "assoc_cos": float(np.mean([assoc_cos(a, b) for a, b in combinations(agents, 2)])),
        "speech_index": sp,
        "silence_last": float(np.mean([not t.words for t in log[-q:] if t.kind == "say"])),
        "n_ask": len(asks), "ask_first_half": sum(1 for i, t in enumerate(log) if t.kind == "ask" and i < len(log) // 2),
        "answers": answers[:40],
        "curve": curve,
        "surprise": {a.name: a.surprise_log for a in agents},
        "log": [[t.speaker, t.words, t.kind] for t in log],
        "sec": time.time() - t0,
    }
    out = Path(args.out or ROOT / "results" / "curiosity" / f"n{n}_{args.cond}_seed{s}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"噛み合い {res['mesh_world_first']:.2f}→{res['mesh_world_last']:.2f}（偶然 {res['mesh_world_last_shuffled']:.2f}）"
          f" 意味の一致 {res['meaning_agree']:.2f} 聞き返し {res['n_ask']} 個性 {sp}")
    print(f"保存: {out}")


if __name__ == "__main__":
    main()
