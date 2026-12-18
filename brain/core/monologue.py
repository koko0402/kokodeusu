"""独り言：考えの舞台で燃えている「話題」を言葉にして口に出す。

舞台では関係する概念が数個まとめて燃え、0.5〜1秒ごとに話題ごと切り替わる
（R1 の実験でわかったこと）。そこで「話題」を次のように決める。

  ・100ms ごとに、舞台で 40Hz 以上で燃えている概念の集まりを見る
  ・その集まりが 200ms 以上ほぼ同じ（重なり 50% 以上）なら、1つの話題とみなす
  ・話題の概念を、燃え始めた順に並べたものを「ひと言」として口に出す

まだ助詞や文法はない。1歳半〜2歳ごろの「二語文」（「ワンワン いた」）と
同じ段階の話し方で、言葉を並べるだけ。

口に出した言葉は自分の耳にも入る（内言ループ、仮説 H2）。
self_hear=True のとき、言ったことばの集団を皮質で短く駆動する。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.core.thinker import Thinker


@dataclass
class Utterance:
    t_ms: int
    words: list[str]


@dataclass
class Monologue:
    th: Thinker
    self_hear: bool = True
    hear_mv: float = 20.0
    hear_ms: int = 60
    max_words: int = 4
    hz_on: float = 40.0
    win_ms: int = 100
    stable_ms: int = 200
    log: list[Utterance] = field(default_factory=list)

    def run(self, ms: int, on_say=None, on_step=None) -> list[Utterance]:
        th = self.th
        t = 0
        cur: set[int] = set()
        onset: dict[int, int] = {}
        stable = 0
        said_for: set[int] = set()
        queue: list[int] = []   # 自分の耳に入れる途中のことば
        q_left = 0
        while t < ms:
            cnt = np.zeros(th.m, dtype=np.float32)
            for _ in range(self.win_ms):
                ext = 0.0
                if self.self_hear and queue:
                    ext = np.where(th.of_c == queue[0], self.hear_mv, 0.0).astype(np.float32)
                    q_left -= 1
                    if q_left <= 0:
                        queue.pop(0)
                        q_left = self.hear_ms
                sc, sg = th.step(ext)
                if on_step:
                    on_step(sc, sg)
                if sg.any():
                    cnt += np.bincount(th.of_g[sg], minlength=th.m)
                t += 1
            hz = cnt / th.cfg.kg / self.win_ms * 1000
            now = set(np.flatnonzero(hz >= self.hz_on).tolist())
            for c in now - set(onset):
                onset[c] = t
            for c in set(onset) - now:
                onset.pop(c)
            overlap = len(now & cur) / max(len(now | cur), 1)
            if now and overlap >= 0.5:
                stable += self.win_ms
            else:
                stable = 0
                cur = now
                said_for = set()
            if stable >= self.stable_ms and cur and not (cur <= said_for):
                # 燃え始めた順に、まだ言っていない概念を並べる
                new = sorted((cur | now) - said_for, key=lambda c: onset.get(c, t))[: self.max_words]
                if new:
                    u = Utterance(t, [th.concepts[c] for c in new])
                    self.log.append(u)
                    if on_say:
                        on_say(u)
                    said_for |= set(new) | cur
                    if self.self_hear:
                        queue.extend(new)
                        q_left = self.hear_ms
        return self.log
