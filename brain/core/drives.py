"""欲求と身体の状態（P1.5「自分の状態で考えることが変わる」）。

これまでの脳は、連想の結合とゆらぎだけで考えが流れていた。何を考えるかに
「自分の状態」が関わらないので、強い連想の話題（空・鳥・夜・夢など）を何度もくり返す。
人は、お腹が空けば食べ物のことを、さみしければ友達のことを考え、驚いたことは
あとで何度も思い返す。この「状態が考えを選ぶ」部分をここで足す。

3つのしくみ（どれも仮説。if 文で話題を選ぶのではなく、ニューロンへの入力の強さだけを変える）

1. 内受容（身体と気持ちの状態 → 皮質）  仮説 H8
   眠気・さみしさ・疲れ・知りたい気持ちを 0〜1 の量で持ち、それぞれの言葉の
   皮質の集団（「眠い」「さみしい」「疲れる」「知りたい」）を、量に比例した強さで
   ずっと押す。島皮質が身体の状態を皮質に伝えるのをまねたもの（Craig 2009 をもとにした仮説）。
   押された集団は、経験で育った連想の結合を通して関係する概念を下ごしらえするので、
   状態に合った話題が舞台で燃えやすくなる。状態ごとに専用の回路は作らない。

2. 気になる（驚き → 舞台）  仮説 H9
   経験を聞いたとき、前の語から連想で予想していなかった語が来たら「驚き」が大きい。
   驚いた組の概念に「気になる印」をつけ、印の強さだけ舞台の集団を少し押す。
   中脳のドーパミン細胞が予想外のことに反応し、その後の注意と学習を強めるのをまねた
   （Schultz 1997, Lisman & Grace 2005 をもとにした仮説）。
   起きて考えている間の学習（thinker.awake_lr）がオンなら、気になる組を舞台で一緒に
   考えるたびに皮質の連想が育ち、予想できるようになると驚きが減って印が外れる（解決）。

3. 退屈（くり返し → ゆらぎの強さ）  仮説 H10
   最近の舞台の様子が、少し前の様子と似ているほど「退屈」が増え、ゆらぎ（ノイズ）を
   強める。青斑核のノルアドレナリンが、うまくいかないときに探索を増やすという説
   （Aston-Jones & Cohen 2005 の適応的ゲイン理論）をもとにした仮説。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.core.thinker import Thinker

# 身体と気持ちの状態 → それを感じたときに皮質で燃える言葉
BODY_WORDS = {"眠気": "眠い", "さみしさ": "さみしい", "疲れ": "疲れる", "好奇心": "知りたい"}


@dataclass
class DriveConfig:
    # 舞台の中は強い抑制（平均約70mV）がかかっていて、外から mV を足してもほぼ効かない
    # （12〜30mV を足しても話題は変わらなかった）。そこで「増幅率」を変える。
    intero_gain: float = 1.0    # 状態が 1 のとき、その言葉と連想先の舞台の利得を最大 (1+この値) 倍
    # 皮質の言葉の集団を直接押す強さ [mV]。この脳の皮質は、舞台からの放送と全体の抑制で
    # 100mV 前後の電流がつねに出入りしている。12〜25mV では埋もれて効かず、
    # 100mV 前後で初めて考えの中身が変わった（実験E2の予備調整）。
    intero_mv: float = 100.0
    salience_gain: float = 1.0  # 気になる印が 1 のとき、その概念の舞台の利得を (1+この値) 倍
    # 欲求や気になる印がある概念は、飽き（ゆっくりした疲れ）がたまりにくくなる。
    # 1/(1 + この値×強さ) 倍。0 で使わない（仮説 H8b：興味のあることには飽きにくい）
    anti_habituation: float = 0.0
    salience_mv: float = 100.0  # 気になる印が 1 のとき、その概念の皮質の集団を押す強さ [mV]
    # 仮説 H9b：気になることは一度に1つだけ考える。いちばん驚いた組だけに印の入力を出し、
    # その組を focus_ms のあいだ考えたら（2つが同時に燃えた時間の合計）、次の組に移る。
    # False だと、気になる組すべてに同時に入力が出る（E3 の最初の版。全部が混ざった）。
    focus_one: bool = False
    # 仮説 H15（欲求の優先順位）：眠気・さみしさ・疲れのいちばん強いものを need として、
    # 気になる印の強さを (1 - need) ** need_priority 倍にする。0 で使わない。
    # 強い欲求があるときは、気になることより欲求のほうに注意が向く、という仮説。
    need_priority: float = 0.0
    focus_ms: float = 4000.0
    focus_timeout_ms: float = 8000.0   # これだけ考えても2つが一緒に燃えなければ、あきらめて次へ
    # 仮説 H12（三要素学習）：起きている間の学習は、気になる組の2つが同時に燃えた瞬間
    # （「わかった」のとき）だけ、その2つの概念にだけ起きる。ドーパミンの一時的な放出が
    # 学習の「許可」になる、という三要素学習則（Frémaux & Gerstner 2016 など）をもとにした仮説。
    # 0 で使わない。使うときは focus_one=True と組み合わせる。
    insight_lr: float = 0.0
    tau_salience_s: float = 120.0   # 印は何もしなくても2分ほどで薄れる
    resolve_thr: float = 0.5    # 驚きがこれより下がったら解決とみなして印を外していく
    surprise_thr: float = 0.85  # これより大きい驚きに印をつける
    max_tags_per_episode: int = 1
    boredom_gain: float = 0.0   # 退屈 1 のとき、ゆらぎを (1 + gain) 倍にする。0 で使わない
    base_noise: float = 1.0     # 退屈していないときのゆらぎの倍率（気質, 実験E6）
    tau_fast_ms: float = 300.0  # 「いまの舞台」の時定数
    tau_slow_ms: float = 5000.0  # 「最近の舞台」の時定数
    tau_bored_ms: float = 2000.0


@dataclass
class Drives:
    th: Thinker
    cfg: DriveConfig = field(default_factory=DriveConfig)
    body: dict = field(default_factory=lambda: {k: 0.0 for k in BODY_WORDS})
    salience: np.ndarray | None = None
    pairs: list = field(default_factory=list)   # 気になる組 [(a, b, 驚き)]
    boredom: float = 0.0

    def __post_init__(self) -> None:
        m = self.th.m
        if self.salience is None:
            self.salience = np.zeros(m, dtype=np.float32)
        self.fast = np.zeros(m, dtype=np.float32)
        self.slow = np.zeros(m, dtype=np.float32)
        self.queue: list = []        # 1つずつ考えるときの順番待ち [(a, b, 驚き)]
        self.focus = None            # いま考えている組
        self.focus_t = 0.0
        self.focus_wall = 0.0
        self.done_focus: list = []
        self.gave_up: list = []
        self.intent: dict = {}       # 話す意図（H16）
        self.spoken = None           # 言った言葉への飽き（H17）
        self.habit = None            # 考えた話題への、日をまたぐ慣れ（H23）
        self.habit_k = 0.0
        self.apply()

    # ---- 予想と驚き --------------------------------------------------------
    def predict(self, prev: str) -> np.ndarray:
        """前の語の集団から、連想の結合を通ってほかの概念にどれだけ入力が届くか（予想）。"""
        A = self.th.concept_assoc()
        return A[self.th.index[prev]]

    def surprise(self, a: str, b: str) -> float:
        """a の次に b が来たときの驚き（0〜1）。a からの予想の中で b がどれだけ低いか。"""
        p = self.predict(a)
        top = float(np.sort(p)[-5:].mean()) + 1e-6   # よく予想される上位5つの平均を基準にする
        return float(np.clip(1.0 - p[self.th.index[b]] / top, 0.0, 1.0))

    def hear(self, episode: list[str]) -> list[tuple[str, str, float]]:
        """出来事を聞く前に、となりあう語の組ごとの驚きを測り、大きいものに印をつける。

        印をつけるのは1つの出来事につき、いちばん驚いた組だけ（max_tags_per_episode）。
        「朝 鳥 歌う 気持ちいい」のように3組とも予想外だと、3組すべてに印がついて
        その出来事だけを考え続けた（E5 の予備実行）。
        """
        found = []
        for a, b in zip(episode, episode[1:]):
            s = self.surprise(a, b)
            if s >= self.cfg.surprise_thr:
                found.append((a, b, s))
        found = sorted(found, key=lambda x: -x[2])[: self.cfg.max_tags_per_episode]
        for a, b, s in found:
            for w in (a, b):
                i = self.th.index[w]
                self.salience[i] = max(self.salience[i], s)
        self.pairs.extend(found)
        self.queue.extend(found)
        self.queue.sort(key=lambda x: -x[2])
        self.apply()
        return found

    # ---- ニューロンへの入力に変える -------------------------------------------
    def state_map(self, word: str) -> np.ndarray:
        """状態の言葉の集団が、学習ずみの連想の結合を通して各概念に届ける強さ（0〜1）。

        状態ごとの専用の配線は作らず、経験で育った「その言葉 → ほかの概念」の結合を
        そのまま使う（その言葉が、注意の偏りを作る上位の信号として働く。
        Desimone & Duncan 1995 の「偏りのある競合」をもとにした仮説）。
        """
        A = self.th.concept_assoc()
        i = self.th.index[word]
        a = A[i] / max(float(A[i].max()), 1e-6)
        a[i] = 1.0
        return a.astype(np.float32)

    def apply(self) -> None:
        th, c = self.th, self.cfg
        if not hasattr(self, "_maps"):
            self._maps = {s: self.state_map(w) for s, w in BODY_WORDS.items() if w in th.index}
        gain = np.ones(th.m, dtype=np.float32)
        cb = np.zeros(th.nc, dtype=np.float32)
        for state, a in self._maps.items():
            lv = self.body.get(state, 0.0)
            if lv > 0:
                gain += c.intero_gain * lv * a
                if c.intero_mv:
                    cb[th.of_c == th.index[BODY_WORDS[state]]] += c.intero_mv * lv
        sal = self.salience
        if c.focus_one:
            sal = np.zeros_like(self.salience)
            if self.focus is None and self.queue:
                self.focus, self.focus_t, self.focus_wall = self.queue.pop(0), 0.0, 0.0
            if self.focus is not None:
                for w in self.focus[:2]:
                    sal[th.index[w]] = self.salience[th.index[w]]
        if c.need_priority > 0:
            need = max(self.body.get(k, 0.0) for k in ("眠気", "さみしさ", "疲れ"))
            sal = sal * (1.0 - min(need, 1.0)) ** c.need_priority
        gain += c.salience_gain * sal
        if c.salience_mv and sal.any():
            cb += c.salience_mv * sal[th.of_c]
        if self.habit is not None and self.habit_k > 0:
            gain = gain / (1.0 + self.habit_k * self.habit)
        if self.spoken is not None:   # 言ったことには飽きる（H17、agent.py が設定する）
            gain = gain * (1.0 - self.spoken)
        for word, mv in self.intent.items():   # 話す意図（H16、agent.py が設定する）
            if word in th.index:
                cb[th.of_c == th.index[word]] += mv
        th.g_gain = gain if (gain != 1.0).any() else None
        if c.anti_habituation > 0:
            want = gain - 1.0
            th.G.a2_scale = (1.0 / (1.0 + c.anti_habituation * want))[th.of_g].astype(np.float32) if want.any() else None
        th.c_bias = cb if cb.any() else None

    def update(self, g_counts: np.ndarray, dt_ms: float) -> None:
        """window ミリ秒ごとに呼ぶ。g_counts は概念ごとの舞台の発火数。"""
        c = self.cfg
        x = g_counts / max(g_counts.sum(), 1.0)
        self.fast += (x - self.fast) * (dt_ms / c.tau_fast_ms)
        self.slow += (x - self.slow) * (dt_ms / c.tau_slow_ms)
        if c.boredom_gain > 0:
            nf, ns = np.linalg.norm(self.fast), np.linalg.norm(self.slow)
            sim = float(self.fast @ self.slow / (nf * ns)) if nf > 0 and ns > 0 else 0.0
            self.boredom += (sim - self.boredom) * (dt_ms / c.tau_bored_ms)
            self.th.noise_scale = c.base_noise * (1.0 + c.boredom_gain * max(self.boredom - 0.5, 0.0) * 2.0)
        if c.insight_lr > 0:
            self.th.awake_lr = 0.0      # 「わかった」瞬間以外は学習しない
        if c.focus_one and self.focus is not None:
            a, b = (self.th.index[w] for w in self.focus[:2])
            thr = 0.4 * self.th.cfg.kg * dt_ms / 1000 * 40   # 40Hz の4割以上なら「燃えている」とみなす
            both = g_counts[a] >= thr and g_counts[b] >= thr
            if both:
                self.focus_t += dt_ms
            if c.insight_lr > 0:
                if both:
                    if not getattr(self, "_learning", False):
                        # 学習の余韻（直前に聞いた出来事の発火の記録）を消してから学ぶ。
                        # 消さないと、前に聞いた出来事の細胞まで、気になる2つと結ばれてしまう。
                        self.th.assoc.x[:] = 0
                        self.th.assoc.y[:] = 0
                    mask = np.zeros(self.th.m, dtype=bool)
                    mask[[a, b]] = True
                    self.th.learn_mask, self.th.awake_lr = mask, c.insight_lr
                self._learning = bool(both)
            self.focus_wall += dt_ms
            if self.focus_t >= c.focus_ms:
                self.done_focus.append(self.focus)
                self.focus = None
                self.apply()
            elif self.focus_wall >= c.focus_timeout_ms:
                self.gave_up.append(self.focus)
                self.focus = None
                self.apply()
        # 気になる印：時間で薄れる。組が予想できるようになっていれば（解決）早く外れる
        self.salience *= np.float32(np.exp(-dt_ms / (c.tau_salience_s * 1000.0)))

    def check_resolved(self) -> list[tuple[str, str, float]]:
        """気になる組の驚きを測り直す。解決した組の印を外す（数秒に1回呼べば十分）。"""
        still, done = [], []
        for a, b, s0 in self.pairs:
            s = self.surprise(a, b)
            (done if s < self.cfg.resolve_thr else still).append((a, b, s))
        self.pairs = [(a, b, s) for a, b, s in still]
        keep = {self.th.index[w] for a, b, _ in still for w in (a, b)}
        for a, b, _ in done:
            for w in (a, b):
                i = self.th.index[w]
                if i not in keep:
                    self.salience[i] *= 0.3
        self.apply()
        return done


def run_with_drives(th: Thinker, dr: Drives | None, ms: int, window: int = 20,
                    resolve_every_ms: int = 2000, body_fn=None, on_window=None) -> dict:
    """欲求を動かしながら考えさせ、舞台の発火率（20ms 窓×概念）と状態の記録を返す。

    body_fn(t_ms, drives) で、時間とともに身体の状態を変えられる（さみしさが増える、など）。
    """
    n_win = ms // window
    g_hz = np.zeros((n_win, th.m), dtype=np.float32)
    log = []
    for wi in range(n_win):
        t0 = wi * window
        if dr is not None and body_fn is not None:
            body_fn(t0, dr)
            dr.apply()
        acc = np.zeros(th.m, dtype=np.float32)
        for _ in range(window):
            _, sg = th.step()
            if sg.any():
                acc += np.bincount(th.of_g[sg], minlength=th.m)
        g_hz[wi] = acc / th.cfg.kg / window * 1000
        if dr is not None:
            dr.update(acc, window)
            if resolve_every_ms and t0 % resolve_every_ms == 0 and dr.pairs:
                dr.check_resolved()
            if wi % 50 == 0:
                log.append({"t": t0, "boredom": dr.boredom, "noise": th.noise_scale,
                            "salience_sum": float(dr.salience.sum()), "pairs": len(dr.pairs),
                            **{k: v for k, v in dr.body.items()}})
        if on_window:
            on_window(wi, g_hz[wi])
    return {"g_hz": g_hz, "log": log, "window": window}
