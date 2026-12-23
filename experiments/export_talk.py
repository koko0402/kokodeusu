"""先生が去った後の4体が、言葉をかわしながら暮らすようすを、箱庭で再生できる形にする。

    python experiments/export_talk.py --box 0       （先に talk_life.py --box 0 を回しておく）

hakoniwa/body-data.js に、教師なしのはじめの4分と最後の4分を足す。
中身は talk_life.py の free とまったく同じ計算（乱数も同じ）。会話は1秒に1回起こりうるので、
吹き出しは重ならない分だけを選んで出す（猫と本棚の話を優先）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain.core.garden import Garden  # noqa: E402
from brain.core.words import Words  # noqa: E402
from export_body import HZ, ROOT, snap  # noqa: E402
from talk_life import free, make_body, names  # noqa: E402

HEAD = "window.HAKONIWA_BODY="


def text(ws: list[str]) -> str:
    return "".join(ws).replace("おなかすいた", "おなか すいた").replace("ごはん食べ", "ごはん 食べ").replace("ふとん寝", "ふとん 寝") \
        .replace("みんな話", "みんな 話").replace("何してるの", "何 してるの").replace("どこ行くの", "どこ 行くの") or "……"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=int, default=0)
    ap.add_argument("--minutes", type=int, default=25)
    ap.add_argument("--clip", type=int, default=4)
    a = ap.parse_args()
    w = Words(4, a.box)
    z = np.load(ROOT / f"results/words_seed{a.box}.npz")
    w.w_out[:], w.h_mean[:] = z["w_out"], z["h_mean"]
    b = make_body(Garden(), a.box, 900 + a.box)
    w.rng = np.random.default_rng(a.box + 91)
    n, c = a.minutes * 60, a.clip * 60
    clips = [{"label": x, "from": s, "rows": [[] for _ in range(4)], "w": [np.round(b.weights() * 100).astype(int).tolist()], "talk": []}
             for x, s in (("言葉・はじめ", 0), ("言葉・その後", n - c))]
    k = [0]

    def rec(b) -> None:
        t = k[0] / 10
        k[0] += 1
        if k[0] % (10 // HZ) == 0:
            for q in clips:
                if q["from"] <= t < q["from"] + c:
                    for m, r in enumerate(snap(b)):
                        q["rows"][m].append(r.tolist())

    log: list = []
    ag = free(w, b, a.minutes, np.random.default_rng(a.box + 90), False, log, rec=rec)
    busy: list[tuple[float, float]] = []
    for t, i, j, kind, k, ask, out in sorted(log, key=lambda e: (not (e[3] == "名前" and e[4] >= 3), e[0])):
        turns = ([[j, i, ask]] if j >= 0 else []) + [[i, j, out]] if kind == "名前" else [[(i, j)[m % 2], (j, i)[m % 2], x] for m, x in enumerate(out)]
        turns = [x for x in turns if x[2]]                      # 言葉が出なかったところは吹き出しにしない
        end = t + len(turns) * 1.9 + 1.5
        if not turns or any(t < e and s < end for s, e in busy):
            continue
        busy.append((t, end))
        for q in clips:
            if q["from"] <= t < q["from"] + c:
                q["talk"] += [[round(t - q["from"] + m * 1.9, 1), s, to, text(ws)] for m, (s, to, ws) in enumerate(turns)]
    for q in clips:
        q["talk"].sort()
    p = ROOT / "hakoniwa/body-data.js"
    d = json.loads(p.read_text()[len(HEAD):].rstrip().rstrip(";"))
    d["clips"] = [x for x in d["clips"] if "talk" not in x] + clips
    p.write_text(HEAD + json.dumps(d, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(ag[-1], names(w), p.stat().st_size)
    print(*clips[1]["talk"][:60], sep="\n")


if __name__ == "__main__":
    main()
