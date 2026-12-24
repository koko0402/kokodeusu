"""ターミナルで話せる版：日常会話を教わった会話野と、「なんで？」の回路をつないだもの。

  python experiments/chat.py            # 話す（はじめての起動は会話の練習に数分かかる）
  python experiments/chat.py --demo     # 決まった台本で話してみせる

話し方
  ふつうに日本語で打ってください（区切りは要りません）。
  何も打たずに Enter を押すと、向こうから気になっていることを聞いてきます。
  「なんで雨が降るの？」のように聞くと、知っている理由をつなげて答えます。知らなければ聞き返します。
  聞き返されたら「雲ができるからだよ」のように答えると覚えます（次に起動しても覚えています）。

コマンド
  /なんで   いま知りたいこと上位5つ
  /考える   ひとりで考える時間（夜の考え事）。思いついた仮説を見せる
  /終わり   保存して終わる

第2版（2026-12-23）：返事は会話野（LIF）が選び、{場所} などの枠に相手が言った言葉を入れて話す。
相手の名前・好きなもの・さっきの話題を覚える。知らない言葉は「〇〇って何？」と聞いて覚える。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain.core.conversation import Conversation  # noqa: E402
from brain.core.talk import TalkArea  # noqa: E402
from brain.core.why import WhyMind, load_world, scene  # noqa: E402
from talk_v2 import build, train  # noqa: E402

NAME = "アマデウス"
MODEL = os.path.join(ROOT, "results/chat_model_v2.npz")
STATE = os.path.join(ROOT, "results/chat_why_state.npz")
SLOTS_LEARNED = os.path.join(ROOT, "results/chat_new_words.tsv")


class Amadeus:
    def __init__(self) -> None:
        scenes, slots, self.lex = build(slot=True, hold_out=False)
        self.ta = TalkArea(self.lex, seed=0)
        d = np.load(MODEL) if os.path.exists(MODEL) else None
        if d is not None and d["w_out"].shape == self.ta.w_out.shape:
            self.ta.w_out, self.ta.b_out, self.ta.h_mean = d["w_out"], d["b_out"], d["h_mean"]
        else:
            print(f"（{NAME}が日常会話を練習しています。はじめの1回だけ、数分かかります）", flush=True)
            train(self.ta, scenes, slots, True, 15, 0,
                  lambda ep, acc: print(f"  {ep + 1}/15日目  手本どおりの語 {acc:.0%}", flush=True))
            os.makedirs(os.path.dirname(MODEL), exist_ok=True)
            np.savez_compressed(MODEL, w_out=self.ta.w_out, b_out=self.ta.b_out, h_mean=self.ta.h_mean)
        # 「なんで？」の回路。子どものころ（20日ぶん）は先生に聞きながら暮らした、という状態から始める
        self.world = load_world(os.path.join(ROOT, "data/why/sekai.txt"))
        self.mind = WhyMind(self.world, seed=0)
        if os.path.exists(STATE):
            self.mind.load_state(np.load(STATE, allow_pickle=False))
        else:
            self._childhood(days=20)
        self.conv = Conversation(self.ta, self.lex, slots, scenes, mind=self.mind)
        if os.path.exists(SLOTS_LEARNED):                       # 前に教わった言葉
            for line in open(SLOTS_LEARNED, encoding="utf-8"):
                w, cat = line.rstrip("\n").split("\t")
                self.conv.slot_of[w] = cat
                self.lex.add(w)
                self.conv.asked_words.add(w)
        self.base_words = set(self.conv.slot_of)

    def _childhood(self, days: int) -> None:
        rng = np.random.default_rng(0)
        w = self.world
        for _ in range(days):
            for _ in range(15):
                self.mind.observe(scene(w, rng))
            for _ in range(2):
                q = self.mind.choose_question()
                if q:
                    self.mind.hear_answer(q[0], q[1], q[2], w.cause.get(q[1]))
            self.mind.ponder()

    def save(self) -> None:
        np.savez_compressed(STATE, **self.mind.state())
        new = {w: c for w, c in self.conv.slot_of.items() if w not in self.base_words}
        if new:
            with open(SLOTS_LEARNED, "a", encoding="utf-8") as f:
                for w, c in new.items():
                    f.write(f"{w}\t{c}\n")

    def respond(self, line: str) -> str:
        return self.conv.respond(line)

    def top_wants(self, k: int = 5) -> list[str]:
        q = self.mind.curiosity()
        return [f"{self.world.events[i].replace(' ', '')}（{q[i]:.2f}）" for i in np.argsort(-q)[:k] if q[i] > 0]

    def think(self) -> list[str]:
        out = []
        for b, a, sure in self.mind.ponder():
            e = self.world.events
            out.append(f"{e[b].replace(' ', '')} のは {e[a].replace(' ', '')} から" + ("……たぶん、そう。" if sure else "？　今度聞いてみよう。"))
        return out or ["（考えてみたけど、思い当たることがなかった）"]


DEMO = ["おはよう", "うん、眠れたよ", "私はかいと", "名前は？", "昨日水族館に行った", "からあげを食べた",
        "うん、おいしかった", "週末ポケモンセンターに行った", "お店だよ", "なんで雨が降るの？", "おなかすいた",
        "ぎょうざが食べたい", "今日は雪が降ってる", "気温が下がるからだよ", "", "知らない",
        "私の名前覚えてる？", "おやすみ"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="覚えた理由を消して、子どものころからやり直す")
    a = ap.parse_args()
    if a.fresh and os.path.exists(STATE):
        os.remove(STATE)
    am = Amadeus()
    print(f"\n{NAME}：はじめまして。何か話しかけてね。（何も打たずに Enter で、向こうから話しかけます。/終わり で終了）\n")
    lines = iter(DEMO) if a.demo else None
    while True:
        try:
            if lines is not None:
                line = next(lines)
                print(f"あなた：{line}")
            else:
                line = input("あなた：")
        except (StopIteration, EOFError, KeyboardInterrupt):
            break
        if line.strip() == "/終わり":
            break
        if line.strip() == "/なんで":
            print("（いま知りたいこと）", "、".join(am.top_wants()))
            continue
        if line.strip() == "/考える":
            for t in am.think():
                print(f"{NAME}（ひとりごと）：{t}")
            continue
        print(f"{NAME}：{am.respond(line)}")
    if not a.demo:
        am.save()
        print("（覚えたことを保存しました）")


if __name__ == "__main__":
    main()
