"""会話の流れをまとめる部分（第2版, 2026-12-23）。前頭前野の作業記憶に当たる。

本人の依頼「コミュニケーションができる程度には賢くさせて」に向けて、第1版から作り変えたところ。

  1. 言葉の枠（仲間分け）
     「水族館」「からあげ」のような言葉は、会話野には {場所} {食べ物} という枠として入る。
     会話野が返事に {場所} を出したら、相手がさっき言った言葉（いま覚えている、その仲間の言葉）を
     そのまま口に出す。だから会話で一度も聞いたことのない言葉でも「水族館に行ったんだ！」と返せる。
     子どもが「〇〇に行った」という言い回しの型を、中身を入れ替えて使えるようになるのと同じ考え方
     （Tomasello 2003 の、型にあてはめて話す段階）。
  2. 会話の記憶
     ・いまの話題：最近出た {場所} {人} などの言葉を、仲間ごとに覚えておく（次のターンでも使う）
     ・相手のこと：名前・好きなもの（会話野が「覚えておくね」の返事を選んだときに覚える）
     ・直前の自分の言葉：次の返事の手がかりとして会話野に入れる
  3. 気分
     気分は3つの値がゆっくりゆらぐ。いちばん強いものが会話野に入り、同じ場面でも言い方が変わる。
  4. 「なんで？」
     ・知らない言葉（どの仲間にもない、漢字やカタカナのかたまり）が出たら「〇〇って何？」と聞く。
       「食べ物だよ」と教わったら仲間に入れ、さっきの話にもう一度返事をする。
     ・知っている出来事が話に出て、理由がわからなければ「なんで〜の？」と聞く。
     ・聞き返したあと、相手の返事が答えのとき（「〜から」「知らない」）だけ答えとして受け取る。
       関係のない話だったら、聞いたことはいったん置いて、その話に返事をする。

ここだけはニューロンではなく、ふつうのプログラムの変数で書いている（記憶の入れ物と、取り出す決まり）。
返事の言葉を選ぶのは会話野（LIF）、理由を覚えて考えるのは「なんで？」の回路（LIF）。
"""

from __future__ import annotations

import re

import numpy as np

from brain.core.talk import Lexicon, Scene, TalkArea, detok, is_slot
from brain.core.why import WhyMind, say_explain, say_why

PARTICLES = {"が", "を", "に", "は", "で", "の", "と", "より", "へ", "も"}
DUNNO = ("知らない", "わからない", "わかんない", "しらない", "知らん")
ANSWER = ("から", "ので", "ため")
# 「〇〇って何？」への答えに出てくる仲間の呼び方
CATEGORY_WORDS = {
    "{場所}": ("場所", "ところ", "お店", "店", "建物"),
    "{食べ物}": ("食べ物", "食べもの", "料理", "お菓子", "おかし", "飲み物"),
    "{活動}": ("スポーツ", "遊び", "趣味", "競技", "習い事", "ゲーム"),
    "{物}": ("物", "もの", "道具"),
    "{人}": ("人", "家族", "友達"),
    "{教科}": ("教科", "授業", "科目"),
}
CAT_NAME = {"{場所}": "場所", "{食べ物}": "食べ物", "{活動}": "遊び", "{物}": "もの", "{人}": "人", "{教科}": "教科"}


def stem(w: str) -> str:
    s = re.sub(r"[ぁ-ん]+$", "", w)
    return s or w


def looks_like_word(chunk: str) -> bool:
    """知らない文字のかたまりが「言葉」らしいか（漢字かカタカナを含む2文字以上）"""
    return len(chunk) >= 2 and bool(re.search(r"[一-龥ァ-ヶー]", chunk))


def _edit(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


class Conversation:
    def __init__(self, ta: TalkArea, lex: Lexicon, slots: dict[str, list[str]], scenes: list[Scene],
                 mind: WhyMind | None = None, seed: int = 0) -> None:
        self.ta, self.lex, self.mind = ta, lex, mind
        self.slot_of: dict[str, str] = {}
        for cat, words in slots.items():
            for w in words:
                self.slot_of[w] = cat
                lex.add(w)
        self.replies = [(r, s) for s in scenes for r in s.replies]
        self.bigrams = set()
        for r, _ in self.replies:
            seq = ["<始>"] + r + ["<終>"]
            self.bigrams.update(zip(seq, seq[1:]))
        self.rng = np.random.default_rng(seed + 300)
        self.mood_v = self.rng.random(3)
        self.topic: dict[str, str] = {}       # 仲間 → いまの話題の言葉
        self.user: dict[str, str] = {}        # 相手のこと（名前・好き）
        self.last: list[str] = []             # 直前の自分の言葉（枠のまま）
        self.pending_why: int | None = None
        self.pending_word: tuple | None = None   # （知らない言葉, そのときの相手のひと言, その前の自分の言葉）
        self.asked_words: set[str] = set()

    # ---- 気分 ----
    def mood(self) -> int:
        self.mood_v = 0.85 * self.mood_v + 0.15 * self.rng.random(3)
        return int(self.mood_v.argmax())

    # ---- 聞いた文 → 会話野に入れる形 ----
    def hear(self, text: str) -> tuple[list[str], list[str]]:
        toks, unknown = self.lex.tokenize(text)
        heard = []
        for w in toks:
            cat = self.slot_of.get(w)
            if cat:
                self.topic[cat] = w
                heard.append(cat)
            else:
                heard.append(w)
        return heard, unknown

    # ---- 返事の枠に、覚えている言葉を入れる ----
    def realize(self, words: list[str]) -> list[str]:
        out = []
        for w in words:
            if w == "{あなた}":
                out.append(self.user.get("名前", "君"))
            elif w == "{好き}":
                out.append(self.user.get("好き", "まだ 聞いて ない"))
            elif is_slot(w):
                out.append(self.topic.get(w, "それ"))
            else:
                out.append(w)
        return out

    def find_event(self, text: str, exclude: int | None = None) -> int | None:
        if self.mind is None:
            return None
        best, best_n = None, 0
        for i, e in enumerate(self.mind.w.events):
            if i == exclude:
                continue
            words = [w for w in e.split() if w not in PARTICLES]
            if words and all(stem(w) in text for w in words) and len(words) > best_n:
                best, best_n = i, len(words)
        return best

    # ---- 1ターン ----
    def respond(self, text: str) -> str:
        text = text.strip()
        if not text:
            return self.spontaneous()
        pre: list[str] = []
        # (a) 「〇〇って何？」の答え
        if self.pending_word:
            word, before, last_before = self.pending_word
            self.pending_word = None
            cat = next((c for c, names in CATEGORY_WORDS.items() if any(n in text for n in names)), None)
            if cat and not any(d in text for d in DUNNO):
                self.slot_of[word] = cat
                self.lex.add(word)
                pre = ["そう", "なんだ", "、", word, "は", CAT_NAME[cat], "なんだ", "ね", "。", "覚えた", "よ", "。"]
                text = before                                   # さっきの話に、もう一度返事をする
                self.last = last_before
            elif any(d in text for d in DUNNO):
                return self._out(["そっか", "。", "じゃあ", "今度", "調べて", "みる", "ね", "。"])
        # (b) 「なんで？」の答え
        if self.pending_why is not None and not pre:
            b = self.pending_why
            if any(d in text for d in DUNNO):
                self.pending_why = None
                self.mind.hear_dunno(b)
                return self._out("そっか 。 じゃあ いつか いっしょ に 考えよう 。".split())
            if any(k in text for k in ANSWER) and "なんで" not in text and "どうして" not in text:
                self.pending_why = None
                return self._out(self._take_answer(b, text))
            self.pending_why = None                              # 答えではない → いったん置いて、話に返事
        heard, unknown = self.hear(text)
        # (c) 知らない言葉
        new = [u for u in unknown if looks_like_word(u) and u not in self.asked_words]
        if new and not pre:
            w = new[0]
            self.asked_words.add(w)
            self.pending_word = (w, text, self.last)
            return self._out(["「", w, "」", "って", "何", "？", "はじめて", "聞いた", "。"])
        # (d) 相手からの「なんで？」
        ev = self.find_event(text)
        if ev is not None:
            self.mind.F[ev] += 1
        if ev is not None and ("なんで" in text or "どうして" in text):
            ch = self.mind.explain(ev)
            if ch:
                return self._out(pre + say_explain(self.mind.w, ev, ch))
            self.pending_why = ev
            return self._out(pre + ["まだ", "わからない", "。"] + say_why(self.mind.w, ev)[:-1] +
                             ["だろう", "？", "知って", "たら", "教えて", "。"])
        # (e) ふつうの返事（会話野）
        raw = self.ta.reply([heard], [self.last], mood=[self.mood()])[0]
        near, dist = self.nearest(raw)
        seq = ["<始>"] + raw + ["<終>"]
        broken = not all(bg in self.bigrams for bg in zip(seq, seq[1:])) or dist > max(2, 0.35 * len(near[0]))
        if broken:
            # 返事が手本のどれからも遠い＝この話への返し方をまだ知らない。崩れた文を言うより、相づちを打って聞く
            raw = ["そう", "なんだ", "。"] if ev is not None else ["そう", "なんだ", "。", "もっと", "聞かせて", "。"]
        elif near[1].memory:                                    # 「覚えておくね」の返事を選んだ → 相手のことを覚える
            for k, v in near[1].memory.items():
                if is_slot(v) and v in self.topic:
                    self.user[k] = self.topic[v]
        out = pre + raw
        # (f) 気になる出来事が話に出たら、返事が問いで終わっていないときだけ「なんで？」と聞く
        if ev is not None and "？" not in raw and self.mind.known()[ev] < 0.5 and not self.mind.root[ev] \
                and self.mind.curiosity()[ev] > 0.2:
            out = out + ["ねえ", "、"] + say_why(self.mind.w, ev)
            self.pending_why = ev
        return self._out(out)

    def nearest(self, raw: list[str]):
        """いちばん近い手本の返事と、その近さ（言葉の入れ替え・抜け・余分の数）"""
        best, bd = self.replies[0], 10 ** 9
        for r in self.replies:
            d = _edit(raw, r[0])
            if d < bd:
                best, bd = r, d
        return best, bd

    def _take_answer(self, b: int, text: str) -> list[str]:
        m = self.mind
        a = self.find_event(text, exclude=b)
        if a is None:                                           # 知らない出来事 → 新しく覚える
            cause = re.sub(r"(から|ので|ため)(だよ|です|かな|ね|よ|だって)?[。！!]*$", "", text).strip()
            a = m.add_event(cause)
        m.hear_answer("why", b, -1, [a])
        e = m.w.events
        out = ["そう", "なんだ", "！"] + e[b].split() + ["の", "は"] + e[a].split() + ["から", "なんだ", "ね", "。"]
        if m.curiosity()[a] > 0.3 and m.known()[a] < 0.5 and not m.root[a]:
            out += ["じゃあ", "、"] + say_why(m.w, a)
            self.pending_why = a
        else:
            out += ["覚えた", "よ", "。"]
        return out

    def spontaneous(self) -> str:
        """何も言われないとき：気になっていることを聞くか、さっきの話題に戻る"""
        if self.topic and self.rng.random() < 0.4:
            cat, w = list(self.topic.items())[-1]
            return self._out(["そういえば", "、", w, "の", "話", "、", "もっと", "聞かせて", "。"])
        if self.mind is not None:
            q = self.mind.choose_question()
            if q is not None:
                kind, b, a = q
                self.pending_why = b
                e = self.mind.w.events
                if kind == "check":
                    return self._out(["ねえ", "、"] + e[b].split() + ["の", "は"] + e[a].split() +
                                     ["から", "？", "ずっと", "考えて", "た", "の", "。"])
                return self._out(["ねえ", "、"] + say_why(self.mind.w, b))
        return self._out("ねえ 、 何 か 話そう よ 。".split())

    def _out(self, words: list[str]) -> str:
        self.last = [w for w in words if w in self.lex.ix]
        return detok(self.realize(words))
