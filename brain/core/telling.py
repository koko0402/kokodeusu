"""覚えた出来事を、自分で文にして言う。

出来事の記憶（events.py）の tell() は、つなぎの語（が・に・を・まし…）を1つずつ開いて、
その役についていた語を読み出す。ここでは、読み出した「語＋つなぎの語」を並べて1つの文にする。

並べる順は人が決めない。聞いた文で「つなぎの語のあとに、次にどのつなぎの語が来たか」を数えておき
（中身の語は飛ばして数える）、文の始まりから、いちばんよく続いたつなぎの語を順にたどる。
「た」「。」のように、前に中身の語がつかないつなぎの語は、そのまま言う。
語の形（渡す→渡し）は、そのつなぎの語の前で聞いた形を使う。
"""
from __future__ import annotations

START = "<始>"
ENDS = ("。", "！", "？", "!", "?")


class FuncOrder:
    def __init__(self, func_words):
        self.func = set(func_words)
        self.next: dict[str, dict[str, int]] = {}     # つなぎの語 → 次のつなぎの語 → 回数
        self.bare: dict[str, list[int]] = {}           # つなぎの語 → [中身の語のあとに来た回数, それ以外]
        self.surf: dict[tuple[str, str], str] = {}     # (基本形, つなぎの語) → 聞いた形

    def learn(self, toks, surfaces=None):
        prev = START
        for t, w in enumerate(toks):
            if w not in self.func:
                continue
            d = self.next.setdefault(prev, {})
            d[w] = d.get(w, 0) + 1
            b = self.bare.setdefault(w, [0, 0])
            after_content = t > 0 and toks[t - 1] not in self.func
            b[0 if after_content else 1] += 1
            if after_content and surfaces is not None:
                self.surf[(toks[t - 1], w)] = surfaces[t - 1]
            prev = w

    def compose(self, said: dict, max_len=14):
        """said = {つなぎの語: (語, 強さ)}。同じ語が2つの役に出たら、強いほうだけ残す。語の列を返す。"""
        best = {}
        for f, (w, s) in said.items():
            if w not in best or s > best[w][1]:
                best[w] = (f, s)
        role = {f: w for w, (f, s) in best.items()}
        out, cur, used, n_role = [], START, set(), 0
        while len(out) < max_len:
            opts = sorted(self.next.get(cur, {}).items(), key=lambda x: -x[1])
            step = None
            for g, _ in opts:
                if g in used:
                    continue
                if g in role and role[g] not in used:
                    step = [self.surf.get((role[g], g), role[g]), g]
                    n_role += 1
                    break
                b = self.bare.get(g, [0, 1])
                if b[1] > b[0] and n_role:   # 前に中身の語がつかないことが多い語
                    step = [g]
                    break
            if step is None:
                break
            out += step
            used.update(step)
            cur = step[-1]
            if cur in ENDS:
                break
        return out
