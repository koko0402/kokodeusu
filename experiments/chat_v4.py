"""第4版の脳とターミナルで話す。

    python experiments/chat_v4.py            # 話す（/終わり で終了）
    python experiments/chat_v4.py --demo     # 決まった話しかけで動作を見る
    python experiments/chat_v4.py --why      # 返事の候補と点数も見せる
    python experiments/chat_v4.py --demo2    # 話した出来事を覚えていて、あとで聞かれると答える

話した文の「〇〇に〇〇を〜した」は出来事の記憶（brain/core/talkmemory.py）にも1回で入る。
「何を〜しましたか？」のように聞くと、覚えた出来事からその役の語を思い出して答える。

始めるときに、読んだ会話を思い出せる形に並べるので1分ほどかかる。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.flowbrain import FlowBrain  # noqa: E402
from experiments.v3_stage1 import load_corpus  # noqa: E402
from experiments.v4_mood import grow_mood  # noqa: E402
from experiments.v4_train import split  # noqa: E402

DEMO = ["こんにちは！", "最近ラーメンにハマってます", "おすすめのお店ありますか？", "昨日は仕事で失敗して、すごく疲れました",
        "体調も悪くて不安です", "週末は何をしていますか？"]
DEMO2 = ["昨日、娘に本を買いました。", "週末は友達と公園で遊びました。", "母が妹に花を渡しました。", "妹が父に手紙を渡しました。",
         "父が母に写真を渡しました。", "何を買ったんだっけ？", "誰と遊んだの？", "どこで遊んだの？",
         "誰が母に渡したの？", "母が誰に渡したの？", "妹が何を渡したの？"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--why", action="store_true")
    ap.add_argument("--demo2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base, flow = ROOT / "results" / "v3_stage1.npz", ROOT / "results" / "v4_flow.npz"
    if not base.exists() or not flow.exists():
        sys.exit("先に python experiments/v3_stage1.py と python experiments/v4_train.py で育ててください")
    print("起きるまで少し待ってください（1分ほど）", flush=True)
    words, utts, dlg, test = load_corpus()
    brain = FlowBrain.load(base, flow, grow_mood(words, utts, dlg, test))
    brain.remember(utts, split(utts, dlg, test)[0][:, 3])
    rng, mine, before = np.random.default_rng(a.seed), None, None
    import fugashi
    from brain.core.talkmemory import TalkMemory
    tagger, events = fugashi.Tagger(), TalkMemory(words[:120], seed=a.seed)
    a.demo = a.demo or a.demo2
    lines = iter(DEMO2 if a.demo2 else DEMO) if a.demo else None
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
        got = events.hear(events.tokens(s, tagger))
        if got is not None:                       # 聞かれた役を、覚えた出来事から思い出せた
            said = events.said or got             # 出来事を順に言い直せたら文で、だめなら語1つで答える
            print("脳   >", said, "　〔覚えていた出来事から〕")
            before, mine = brain.b.tokens(s), np.array(brain.b.tokens(said), np.int64)
            continue
        heard, info = brain.b.tokens(s), {}
        brain.mood.hear(heard)
        out, route, _ = brain.reply(heard, mine, before, rng=rng, info=info)
        for v, r, t in info["候補"][:5] if a.why else []:
            print(f"   {v:5.2f} {r} {t}")
        print("脳   >", brain.b.text(out) or "……", f"　〔機嫌 {brain.mood.m:+.2f}・{route}〕")
        before, mine = heard, np.array(out, np.int64)


if __name__ == "__main__":
    main()
