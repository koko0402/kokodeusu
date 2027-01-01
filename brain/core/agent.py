"""ひとりで暮らす人工脳（統合版）：考える・感じる・気になる・話しかける・眠る。

これまで別々に作った部品を1つにつなぐ。
  MemoryBrain（thinker.py ＋ hippocampus.py） 連想・考えの舞台・海馬・睡眠
  Drives（drives.py）                        身体と気持ちの状態、驚き→気になる、退屈
  話題の切り出し（このファイル）              舞台の様子を 100ms ごとに見て、話題が
                                              200ms 以上続いたら「心の中のひと言」にする

口に出すかどうか（運動の出口）
  心の中のひと言のうち、次のどちらかのときだけ外に向けて話す（話しかける）。
    ・さみしさが speak_thr 以上で、前に話してから speak_gap_ms 以上たっている
    ・気になる組（驚いた組）の2つが同時に舞台で燃えた（「気づいた」）とき
  ここだけは閾値の判定（if 文）で決めている。何を話すか（中身）は舞台が決め、
  話すかどうかの理由は、そのときの内部状態としてかならず記録する（要求 R2）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.core.drives import BODY_WORDS, DriveConfig, Drives
from brain.core.hippocampus import HippoConfig, MemoryBrain


@dataclass
class Say:
    t_ms: int
    words: list[str]
    aloud: bool
    reason: str
    state: dict
    sentence: str = ""   # 言葉の順番の回路（H25）で文にしたもの。口に出したときだけ


@dataclass
class Agent:
    brain: MemoryBrain
    dcfg: DriveConfig = field(default_factory=DriveConfig)
    awake_lr: float = 0.0   # 燃えている概念すべてを学ぶ学習（E7 で堂々めぐりになったので既定はオフ）
    # 起きているときに出来事を聞いたときの、皮質の学習の速さの倍率（仮説 H14）。
    # 1.0 だと、聞いたばかりの出来事が強いかたまりになって、20秒以上ほかのことを考えなくなった（E9）。
    cortex_once: float = 0.3
    speak_thr: float = 0.6
    # 仮説 H16（話す前に、言いたいことを準備する）：さみしさで話しかけたくなったら、すぐには
    # 話さず、prepare_ms のあいだ「さみしい」の皮質の集団を intent_mv だけ余分に押す。
    # 準備を始めて 300ms 以上たってから出てきた話題を口に出す。0 で使わない（実験E12）。
    intent_mv: float = 50.0
    prepare_ms: int = 1500
    # 仮説 H17（言ったことには飽きる）：口に出した言葉の舞台の利得を、spoken_drop だけ下げ、
    # spoken_tau_ms でゆっくり戻す（自分の声を聞いて、同じことを言いにくくなる）。
    # 話す理由の言葉（さみしい）は下げない。0 で使わない。
    spoken_drop: float = 0.0
    spoken_tau_ms: float = 30000.0
    # 仮説 H23（考えた話題への、日をまたぐ慣れ）：舞台で燃えた割合を、起きている時間で
    # habit_tau_ms の移動平均として概念ごとに覚えておき、舞台の利得を 1/(1 + habit_k × 慣れ) にする。
    # 眠っても消えないので、前の日にずっと考えていた話題は、次の日には燃えにくい。0 で使わない。
    habit_k: float = 0.0
    habit_tau_ms: float = 120000.0
    lang: object = None   # 言葉の順番の回路（brain.core.language.LanguageArea）。None なら単語を並べるだけ
    speak_gap_ms: int = 8000
    max_words: int = 4
    log: list[Say] = field(default_factory=list)
    clock: int = 0

    def __post_init__(self) -> None:
        self.dr = Drives(self.brain, self.dcfg)
        self._cur: set[int] = set()
        self._onset: dict[int, int] = {}
        self._stable = 0
        self._said: set[int] = set()
        self._last_aloud = -10**9
        self._insight_done: set[tuple[str, str]] = set()
        self._reply_pending = False   # 話しかけられたら、次のひと言は返事として口に出す
        self.trace: list[dict] = []   # 1秒ごとの状態と舞台の様子
        self._prep_t: int | None = None   # 話す準備を始めた時刻（H16）

    # ---- 外からの出来事 --------------------------------------------------------
    def hear(self, episode: list[str], from_person: bool = False) -> list:
        found = self.dr.hear(episode)
        th = self.brain
        cb, gg = th.c_bias, th.g_gain
        th.c_bias = th.g_gain = None
        lr = th.assoc.lr
        th.assoc.lr = lr * self.cortex_once
        th.experience(episode)
        th.assoc.lr = lr
        th.c_bias, th.g_gain = cb, gg
        if from_person:
            self.dr.body["さみしさ"] = 0.0   # 話しかけてもらえた
            self.dr.apply()
            self._reply_pending = True
            self._heard = set(episode)
        self.clock += len(episode) * (th.cfg.present_ms + th.cfg.gap_ms) + 200
        return found

    # ---- 起きている時間 --------------------------------------------------------
    def live(self, ms: int, body_fn=None, win: int = 100, on_say=None) -> None:
        th, dr = self.brain, self.dr
        th.awake_lr = self.awake_lr
        th.mode = "wake"
        for t0 in range(0, ms, win):
            if body_fn:
                body_fn(t0, dr.body)
                dr.apply()
            cnt = np.zeros(th.m, dtype=np.float32)
            for _ in range(win):
                _, sg = th.step()
                if sg.any():
                    cnt += np.bincount(th.of_g[sg], minlength=th.m)
            dr.update(cnt, win)
            if self.habit_k > 0 and cnt.sum() > 0:
                if dr.habit is None:
                    dr.habit = np.zeros(th.m, dtype=np.float32)
                    dr.habit_k = self.habit_k
                dr.habit += (cnt / cnt.sum() - dr.habit) * np.float32(win / self.habit_tau_ms)
                if (t0 + win) % 1000 == 0:
                    dr.apply()
            if self.spoken_drop > 0 and dr.spoken is not None:
                dr.spoken *= np.float32(np.exp(-win / self.spoken_tau_ms))
                if (t0 + win) % 1000 == 0:
                    dr.apply()
            if self._prep_t is not None and self.clock + t0 + win - self._prep_t >= self.prepare_ms:
                self._end_prep()   # 準備の時間内に話題が出なかったら、準備をやめる（次の機会にまた話そうとする）
            if (self.clock + t0) % 2000 == 0 and dr.pairs:
                dr.check_resolved()
            hz = cnt / th.cfg.kg / win * 1000
            n_log = len(self.log)
            self._topic(set(np.flatnonzero(hz >= 40.0).tolist()), self.clock + t0 + win)
            if on_say and len(self.log) > n_log:
                on_say(self.log[-1])
            if (t0 + win) % 1000 == 0:
                self.trace.append({"t": self.clock + t0 + win, **{k: round(v, 3) for k, v in dr.body.items()},
                                   "on": [th.concepts[c] for c in np.flatnonzero(hz >= 40.0)]})
        th.awake_lr = 0.0
        self.clock += ms

    def _topic(self, now: set[int], t: int) -> None:
        th = self.brain
        for c in now - set(self._onset):
            self._onset[c] = t
        for c in set(self._onset) - now:
            self._onset.pop(c)
        j = len(now & self._cur) / max(len(now | self._cur), 1)
        if now and j >= 0.5:
            self._stable += 100
        else:
            self._stable = 0
            self._cur = now
            self._said = set()
        if self._stable >= 200 and self._cur and not (self._cur <= self._said):
            new = sorted((self._cur | now) - self._said, key=lambda c: self._onset.get(c, t))[: self.max_words]
            if not new:
                return
            words = [th.concepts[c] for c in new]
            self._said |= set(new) | self._cur
            self._emit(t, words, {th.concepts[c] for c in self._cur | now})

    def _emit(self, t: int, words: list[str], on: set[str]) -> None:
        body = dict(self.dr.body)
        aloud, reason = False, "（心の中）"
        # 気になる組が同時に燃えた ＝ 気になっていたことを考えた
        for a, b, s in self.dr.pairs:
            if a in on and b in on and (a, b) not in self._insight_done:
                aloud, reason = True, f"気になっていた「{a}→{b}」のことを考えた（驚き {s:.2f}）"
                self._insight_done.add((a, b))
                words = [a, b] + [w for w in words if w not in (a, b)][: self.max_words - 2]
                break
        if not aloud and self._reply_pending:
            # 聞いた言葉をそのまま返すのではなく、そこから連想した言葉を返す
            rest = [w for w in words if w not in getattr(self, "_heard", set())]
            if rest:
                aloud, reason = True, "話しかけられたので返事をした"
                words = rest
                self._reply_pending = False
        if not aloud and body.get("さみしさ", 0) >= self.speak_thr and t - self._last_aloud >= self.speak_gap_ms:
            if self.intent_mv <= 0:
                aloud, reason = True, f"さみしさ {body['さみしさ']:.2f}"
            elif self._prep_t is None:
                self._start_prep(t)      # この話題は心の中のまま。言いたいことを準備する
            elif t - self._prep_t >= 300:
                aloud, reason = True, f"さみしさ {body['さみしさ']:.2f}・話す準備のあと"
                self._end_prep()
        sentence = ""
        if aloud and self.lang is not None:
            sentence = self._sentence(words, reason)
        if aloud:
            self._last_aloud = t
            if self.spoken_drop > 0:
                th = self.brain
                if self.dr.spoken is None:
                    self.dr.spoken = np.zeros(th.m, dtype=np.float32)
                keep = set(BODY_WORDS.values())
                for w in words:
                    if w not in keep:
                        self.dr.spoken[th.index[w]] = self.spoken_drop
                self.dr.apply()
        self.log.append(Say(t, words, aloud, reason, body, sentence))

    def explain(self, say: Say | None = None) -> str:
        """「どうして？」と聞かれたときに、口に出した言葉の理由を文で答える（H26）。
        理由の言葉（さみしい・不思議）と、理由をつなぐ「から」を言いたい言葉に加え、
        並べ方は言葉の順番の回路にまかせる。理由を言葉にできないとき（返事など）は空文字。"""
        if self.lang is None:
            return ""
        if say is None:
            loud = [x for x in self.log if x.aloud]
            if not loud:
                return ""
            say = loud[-1]
        if say.reason.startswith("さみしさ"):
            content = [w for w in say.words if w != "さみしい"]
            if not content:
                content = ["話す"]   # 「さみしい」だけ言ったときは、話しかけたこと自体が理由の行き先
            return " ".join(self.lang.decode(["さみしい", "から"] + content))
        if say.reason.startswith("気になっていた"):
            # 気になっていた組の2つと「不思議」を文にする（「〜の は 不思議」の形は経験から学ぶ）
            return " ".join(self.lang.decode(say.words[:2] + ["不思議"]))
        return ""

    def answer(self, words: list[str], top: int = 2, ach: float = 0.15, hippo: bool = False) -> tuple[list[str], str]:
        """聞かれたことに、自分の記憶から答える（H32）。

        聞いた言葉（「猫」「好き」）を手がかりに皮質と海馬を押し、ほかにいちばん強く燃えた概念を
        top 個まで答えの言葉にする（思い出しの回路 recall と同じ）。それを聞いた言葉と一緒に、言葉の順番の
        回路で文にする。何も燃えなければ答えの言葉は空。考えの流れは一度止まる。
        既定は皮質だけで思い出す（海馬を使うと、直前に聞いた質問の言葉が答えに混ざった。実験E20）。
        そのため、今日聞いたばかりで眠って移していない出来事には答えにくい。
        """
        br = self.brain
        cues = [w for w in dict.fromkeys(words) if w in br.index]
        if not cues:
            return [], ""
        h, cb, gg = br.hippo, br.c_bias, br.g_gain
        br.hippo = hippo
        br.c_bias = br.g_gain = None   # 気になっている組や欲求の押しは、答えの思い出しに混ぜない
        act = br.recall(cues, ach=ach)
        br.hippo, br.c_bias, br.g_gain = h, cb, gg
        for w in cues:
            act[br.index[w]] = -1
        ans = [br.concepts[i] for i in np.argsort(-act)[:top] if act[i] > 0]
        sent = " ".join(self.lang.decode(cues + ans)) if (self.lang is not None and ans) else " ".join(ans)
        return ans, sent

    def _sentence(self, words: list[str], reason: str) -> str:
        """仮説 H26（理由と問いを言葉にする）：話す理由の言葉も、言いたい言葉に加えて文にする。
        さみしさが理由なら「さみしい」を、気になっていた組なら問いの言葉「どうして」を足す。
        どこに置くか、どの助詞でつなぐかは、言葉の順番の回路が学んだ結合で決める。"""
        if reason.startswith("さみしさ"):
            want = ["さみしい"] + [w for w in words if w != "さみしい"]
        elif reason.startswith("気になっていた"):
            want = ["どうして"] + words[:2]
        else:
            want = list(words)
        return " ".join(self.lang.decode(want))

    def _start_prep(self, t: int) -> None:
        self._prep_t = t
        self.dr.intent = {BODY_WORDS["さみしさ"]: self.intent_mv}
        self.dr.apply()

    def _end_prep(self) -> None:
        self._prep_t = None
        self.dr.intent = {}
        self.dr.apply()

    # ---- 眠る -------------------------------------------------------------------
    def fade_salience(self, ms: int) -> None:
        """仮説 H19：眠っている間も時間は過ぎるので、気になる印もその分だけ薄れる。
        薄れきった組（印 0.1 未満）は、順番待ちからも外す。"""
        dr = self.dr
        dr.salience *= np.float32(np.exp(-ms / (dr.cfg.tau_salience_s * 1000.0)))
        alive = lambda p: min(dr.salience[self.brain.index[w]] for w in p[:2]) >= 0.1
        dr.queue = [p for p in dr.queue if alive(p)]
        dr.pairs = [p for p in dr.pairs if alive(p)]
        if dr.focus is not None and not alive(dr.focus):
            dr.focus = None
        dr.apply()

    def sleep(self, ms: int) -> np.ndarray:
        th = self.brain
        cb, gg = th.c_bias, th.g_gain
        th.c_bias = th.g_gain = None   # 眠っている間は身体の状態や気になる印の入力を止める
        rep = th.sleep(ms)
        th.c_bias, th.g_gain = cb, gg
        self.dr.body["眠気"] = 0.0
        self.dr.body["疲れ"] = 0.0
        self.dr.apply()
        self.clock += ms
        return rep


def set_cortex_std(br, u: float, tau_ms: float = 2000.0, exempt_body: bool = True) -> None:
    """起きている間の皮質の連想の結合に短期抑圧をつける（H30）。

    exempt_body：体の状態の言葉（さみしい・眠い など）の集団は抑圧しない。体からの入力で燃え続ける
    ので、抑圧すると自分の連想（友達・話す など）を呼べなくなり、さみしいときの話しかけが
    「さみしい」1語だけになった（実験E19の1日のデモ）。体からの信号は、連想の結合とは別の道で
    皮質に届く、という扱い（推測）。
    """
    br.std_u_c, br.std_tau_c, br.res_c = u, tau_ms, None
    br.std_exempt = None
    if exempt_body:
        ids = [br.index[w] for w in BODY_WORDS.values() if w in br.index]
        br.std_exempt = np.isin(br.of_c, ids)


def make_agent(concepts: list[str], assoc_w: np.ndarray, seed: int = 0, dcfg: DriveConfig | None = None,
               std_u: float = 0.0, **kw) -> Agent:
    """学習ずみの連想から、海馬つきの脳と欲求をそなえた Agent を作る。

    気になる印は「一度に1組だけ」（focus_one）。全部の組に同時に印を出すと、驚いた概念が
    ひとかたまりで燃え続けて、ほかのことを考えなくなった（実験E3・E5の予備実行）。
    起きている間の学習は「わかった」瞬間の2概念だけ（insight_lr, H12）。燃えている概念を
    すべて学ばせると、30秒で考えが10概念の堂々めぐりに落ちた（実験E7）。
    強い欲求があるときは気になる印を弱める（need_priority, H15、実験E11）。
    std_u > 0 で、起きている間の皮質の連想の結合に短期抑圧をつける（H30、実験E19）。考えの広さは
    戻るが、考えの移り変わりが連想のつながりを失って、でたらめに近くなったので、既定では使わない。
    """
    from brain.core.thinker import ThinkerConfig
    br = MemoryBrain(concepts, ThinkerConfig(seed=seed), HippoConfig(gate_sleep=True))
    br.assoc.w[:] = assoc_w
    set_cortex_std(br, std_u)
    # need_priority（H15）：眠気・さみしさ・疲れが強いときは、気になる印を弱める。
    # 弱めないと、さみしいときも気になることばかり考えて、「さみしい」が考えに出なかった（実験E11）。
    dcfg = dcfg or DriveConfig(salience_mv=100.0, focus_one=True, insight_lr=0.5, need_priority=6.0)
    return Agent(br, dcfg=dcfg, **kw)


__all__ = ["Agent", "Say", "make_agent", "set_cortex_std", "BODY_WORDS"]
