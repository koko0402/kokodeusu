"""第3版の脳とターミナルで話す。

    python experiments/chat_v3.py            # 話す（/終わり で終了）
    python experiments/chat_v3.py --demo     # 決まった話しかけで動作を見る
    python experiments/chat_v3.py --why      # 返事の候補と点数も見せる

返事の型は入っていない。実際の雑談を真似て覚えた重みと記憶だけで返す。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.mimic import MimicBrain  # noqa: E402

MODEL = ROOT / "results" / "v3_stage1.npz"
DEMO = ["こんにちは！", "今日は寒いですね", "趣味は何ですか？", "私は猫を飼っています",
        "週末は何をしていましたか？", "最近ラーメンにハマってます", "おすすめの映画ありますか？",
        "じゃあまた話しましょう"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--why", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not Path(a.model).exists():
        sys.exit("先に python experiments/v3_corpus.py と python experiments/v3_stage1.py で育ててください")
    brain = MimicBrain.load(a.model)
    ear = Path(a.model).with_name("v3_ear.npz")
    if ear.exists():
        brain.load_ear(ear)          # 言う前に自分の文を聞いて確かめる
    rng = np.random.default_rng(a.seed)
    mine, before = None, None
    lines = iter(DEMO) if a.demo else None
    while True:
        try:
            s = next(lines) if lines else input("あなた> ").strip()
        except (StopIteration, EOFError):
            break
        if a.demo:
            print("あなた>", s)
        if not s:
            continue
        if s == "/終わり":
            break
        heard = brain.tokens(s)
        if a.why:
            p, gist, cands = brain.candidates(heard, mine, before, rng)
            sc = sorted(((brain.score(p, gist, heard, c), k, brain.text(c)) for k, c in cands), reverse=True)
            print("   予想:", " ".join(brain.voc.words[i] for i in np.argsort(-p)[:8]))
            for v, k, t in sc[:5]:
                print(f"   {v:6.2f} {k:4} {t}")
        out, route, _ = brain.reply(heard, mine, before, rng=rng)
        print("脳   >", brain.text(out) or "……")
        before, mine = heard, np.array(out, np.int64)


if __name__ == "__main__":
    main()
