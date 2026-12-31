"""実験E1：考えの流れを「話題」単位で測り直す ＋ 退屈で探索が増えるか（仮説 H10）。

R1 の指標（20ms ごとの最強概念の入れ替わり）は、同じ話題の中の順位交代まで数えていた。
ここでは topics.py で話題を切り出し、話題から話題への移り変わりを、
無作為な時刻の話題・出現回数をそろえた無作為な概念と比べる。

条件
  いまの脳     P1＋飽き（今のリポジトリの既定）
  ループなし   舞台→皮質の放送を切る（連想に沿うしくみを切った対照。指標が下がるはず）
  退屈×1、×2   くり返しが続くとゆらぎを強める（drives.py の boredom_gain）

    python experiments/e1_topics.py --seed 0 --sec 120
"""

from __future__ import annotations

import argparse
import json

import common as C
from brain.core.drives import DriveConfig, Drives, run_with_drives


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sec", type=float, default=120.0)
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    ms = int(a.sec * 1000)
    out = {"seed": a.seed, "sec": a.sec, "conds": {}}
    for name, bg, loop in [("いまの脳", 0.0, True), ("ループなし", 0.0, False),
                           ("退屈×1", 1.0, True), ("退屈×2", 2.0, True)]:
        th = C.load_thinker(a.seed)
        th.loop = loop
        dr = Drives(th, DriveConfig(boredom_gain=bg)) if bg else None
        r = run_with_drives(th, dr, ms)
        met, T = C.measure(th, r["g_hz"])
        met["noise_mean"] = float(sum(x["noise"] for x in r["log"]) / len(r["log"])) if r["log"] else 1.0
        met["stream"] = [" ".join(th.concepts[c] for c in t.order[:6]) for t in T[:20]]
        out["conds"][name] = met
        print(f"[{name}] 話題 {met['topics']}（毎分{met.get('topics_per_min', 0):.0f}） 大きさ {met.get('topic_size', 0):.1f} "
              f"関係 {met.get('follow_topic', 0):.2f} / 無作為な時刻 {met.get('null_random_time', 0):.2f} / "
              f"無作為な概念 {met.get('null_random_concept', 0):.2f}  逆戻り {met.get('repeat_rate', 0):.2f} "
              f"種類 {met.get('unique_concepts')} かたより {met.get('entropy_bits', 0):.2f}bit "
              f"思い出し型 {met.get('episode_like', 0):.2f}", flush=True)
    (C.ROOT / "results" / f"e1_topics_seed{a.seed}{a.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
