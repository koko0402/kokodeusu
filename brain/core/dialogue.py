"""会話する2体の人工脳（仮説 H8：人格と感情は会話の中で育つか）。

1体 = 考える回路（Thinker）＋ 話す（舞台の話題を言葉にする）＋ 聞いて覚える
      ＋ 生まれつきの「快・不快」（任意）。

会話の1ターン
  1. 話し手は、聞いたばかりの言葉の余韻が残ったまま自由に考え、
     舞台で 200ms 以上続いた話題を最初のひと言として口に出す（最大 max_ms 待つ）。
  2. 聞き手はそのひと言を「経験」として聞き、連想の結合をヘッブ則で育てる。
     話し手も自分の声を聞いて同じように覚える（自分の言葉からも学ぶ）。
  3. 快・不快を使うとき：自分のひと言への返事が「わかってもらえた」
     （自分の言葉か、自分がそれと結びつけている言葉が返ってきた）なら快、
     ずれていたり黙られたりしたら不快。予想より良かった分だけ、
     さっき口にした話題を「好き」に、悪かった分だけ「嫌い」に寄せる
     （ドーパミンの報酬予測誤差と同じ形）。好きな話題は舞台に上がりやすくなる。

快・不快という「感情の素」は生まれつき入れておく。何を好きになり、
何を嫌いになるか、機嫌がどう動くかは会話で決まる、という切り分けで調べる。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.core.language import CONNECTIVES, LanguageArea, split_clauses
from brain.core.thinker import Thinker, ThinkerConfig


@dataclass
class AgentConfig:
    listen_gain: float = 0.3   # 聞くときに自分の連想を通す割合（解釈の強さ）
    self_learn: bool = True    # 自分の声からも学ぶ
    value: bool = False        # 生まれつきの快・不快を使う
    eta_like: float = 0.15     # 好き嫌いの学習率
    like_mv: float = 6.0       # 好き嫌い 1.0 あたりの、皮質へのかたより [mV]
    like_max: float = 0.5      # 好き嫌いの上限（絶対値）
    like_decay: float = 0.01   # 1ターンごとに好き嫌いが0へ戻る割合（慣れ・飽き）
    tau_mood: float = 20.0     # 機嫌（快の移動平均）のターン数
    habituate: bool = True     # 聞き慣れたひと言ほど学習を弱める（反復抑制）
    habit_tau: float = 30.0    # 聞き慣れが抜けるターン数
    # 相手の言葉を理解しようとする（2026-12-21 追加。既定はすべてオフ）
    attend_mv: float = 0.0     # 返事を考える最初の attend_ms の間、聞いた言葉を皮質で弱く鳴らし続ける
    attend_ms: int = 400       #   （作業記憶に相手の言葉を置いたまま考える＝注意）
    curious: bool = False      # 予想外の言葉ほど強く覚える（予測誤差で学習率を変える）
    surprise_lo: float = 0.4   #   予想どおりの言葉の学習率の倍率
    surprise_hi: float = 1.6   #   まったく予想外の言葉の学習率の倍率
    ask: bool = False          # 知らない言葉を聞き返す
    ask_rel: float = 0.15      #   なじみが全概念の中央値のこの割合以下なら「知らない」
    answer_mv: float = 20.0    # 聞き返されたとき、その言葉を皮質で鳴らす強さ
    grammar: bool = False      # 言語野で助詞・接続語をはさんで話す（2026-12-21 追加）
    # 仮説 H11〜H16（2026-12-22 追加。既定はすべてオフ）
    two_thoughts: bool = False # H11 最初の考えを作業記憶に残したまま2つ目の考えを待ち、接続語でつなぐ
    second_ms: int = 1500      #   2つ目の考えを待つ最大時間
    clause_words: int = 3      #   1つの考え（節）の最大語数
    reward_grammar: bool = False  # H12 伝わった言い方を強め、伝わらない言い方を弱める
    reward_k: float = 0.5
    parse: bool = False        # H12 聞いた文の並びを知っているほど、相手の言葉に強く注意を向けられる
    frames: bool = False       # H13 文の型をまとまりで覚え、型に言葉を当てはめて話す
    choose_partner: bool = False  # H14 好き嫌いで話しかける相手を選ぶ
    partner_beta: float = 6.0
    eta_person: float = 0.3
    night: bool = False        # H15 夜にひとりで、その日の会話で相手が何を伝えていたかを思い返す
    night_n: int = 8           #   一晩に思い返すひと言の数
    mood_mod: bool = False     # H16 機嫌で、好きな話題をどれだけ選びやすいかが変わる
    mood_k: float = 8.0
    tau_mood_slow: float = 100.0
    max_ms: int = 2500         # 話し始めるまで待つ最大時間
    win_ms: int = 100
    stable_ms: int = 200
    hz_on: float = 40.0
    max_words: int = 4


class Agent:
    def __init__(self, name: str, concepts: list[str], seed: int,
                 cfg: AgentConfig | None = None, tcfg: ThinkerConfig | None = None) -> None:
        self.name = name
        self.cfg = cfg or AgentConfig()
        tc = tcfg or ThinkerConfig()
        tc = ThinkerConfig(**{**tc.__dict__, "seed": seed})
        self.th = Thinker(concepts, tc)
        self.th.listen_gain = self.cfg.listen_gain
        m = self.th.m
        self.like = np.zeros(m, dtype=np.float32)   # 話題ごとの好き嫌い（-1〜1）
        self.r_bar = 0.0                             # 返事への期待（快の平均）
        self.mood = 0.0
        self.mood_log: list[float] = []
        self.last_said: list[int] = []
        self.familiar: dict[frozenset, float] = {}   # ひと言ごとの聞き慣れ
        self.heard: list[int] = []                   # 最後に聞いた相手のひと言
        self.pending_ask: str | None = None          # 次の番で聞き返したい言葉
        self.asked_last = False
        self.surprise_log: list[float] = []
        self.lang = LanguageArea(concepts)
        self.recent: list[int] = []                  # 最近の会話に出た概念（興味のもと）
        self.reading: dict[str, int] = {}            # 本ごとに読んだ文の数
        self.lang.use_frames = self.cfg.frames
        self.last_clauses: list[list[int]] = []      # 直前のひと言の考え（節）ごとの概念
        self.last_text: list[str] = []
        self.heard_fluency = 1.0
        self.like_person: dict[str, float] = {}      # 相手ごとの好き嫌い（H14）
        self.mood_slow = 0.0                         # ふだんの機嫌（H16）
        self.body_mood = 0.0                         # 体の状態からくる機嫌（生活の実験。ふだんは0）
        # 接続語の意味（H11）：本や会話で接続語が出てきたとき、前後の考えの関係を覚えておく。
        # 関係 = [前の考えから後の考えがどれだけ連想されるか, 2つの考えがどれだけ似ているか]
        self.conn_feat: dict[str, list] = {}
        self.reflections: list[tuple[list[str], list[str]]] = []

    # ---- 言葉の並びを覚える ----------------------------------------------------
    def relation(self, left: list[int], right: list[int]) -> np.ndarray:
        A = self.th.concept_assoc()
        np.fill_diagonal(A, 0.0)
        amax = float(A.max()) or 1.0
        f1 = float(A[np.ix_(left, right)].max()) / amax
        ra, rb = A[left].mean(axis=0), A[right].mean(axis=0)
        den = float(np.linalg.norm(ra) * np.linalg.norm(rb))
        f2 = float(ra @ rb) / den if den > 0 else 0.0
        return np.array([f1, f2])

    def learn_text(self, tokens: list[str], gain: float = 1.0) -> None:
        self.lang.learn(tokens, gain=gain)
        if not self.cfg.two_thoughts or not any(w in CONNECTIVES for w in tokens):
            return
        clauses, conns = split_clauses(tokens)
        idx = self.th.index
        for (l, r), c in zip(zip(clauses, clauses[1:]), conns):
            li, ri = [idx[w] for w in l if w in idx], [idx[w] for w in r if w in idx]
            if li and ri:
                f = self.relation(li, ri)
                acc = self.conn_feat.setdefault(c, [np.zeros(2), 0.0])
                acc[0] = acc[0] + gain * f
                acc[1] += gain

    def choose_connective(self, left: list[int], right: list[int]) -> str | None:
        """2つの考えの関係が、覚えた接続語の使われ方にいちばん近いものを選ぶ。知らなければ None。"""
        known = {c: (v[0] / v[1], v[1]) for c, v in self.conn_feat.items() if v[1] > 0}
        if not known:
            return None
        f = self.relation(left, right)
        sc = {c: -float(((f - m) ** 2).sum()) / 0.02 + 0.3 * np.log(n) for c, (m, n) in known.items()}
        return max(sc, key=sc.get)

    # ---- 話す ---------------------------------------------------------------
    def _bias(self) -> np.ndarray | float:
        if not self.cfg.value or not self.like.any():
            return 0.0
        # 好き嫌いは「どれを選びやすいか」だけを変え、全体の興奮は変えない（平均を引く）。
        # 平均を引かないと、好きな話題が増えるほど皮質全体が興奮して舞台に候補が
        # 押し寄せ、どの考えもまとまらずに黙り込んでしまった（第1版で確認）。
        b = self.like - self.like.mean()
        if self.cfg.mood_mod:
            # 機嫌がいつもより良いときは好きな話題に寄り、悪いときは好き嫌いが薄れて
            # ふだん選ばない話題も出やすくなる（H16）。
            b = b * float(np.clip(1.0 + self.cfg.mood_k * (self.mood - self.mood_slow), 0.2, 3.0))
        return (self.cfg.like_mv * b)[self.th.of_c]

    def _cue(self, ids: list[int], mv: float) -> np.ndarray:
        m = np.isin(self.th.of_c, ids)
        return np.where(m, mv, 0.0).astype(np.float32)

    def speak(self, cue: list[str] | None = None, avoid_cue: bool = False) -> list[str]:
        """舞台で続いた話題を口に出す。

        cue を渡すと（聞き返されたとき）その言葉を皮質で鳴らしながら考える。
        attend_mv > 0 なら、最後に聞いた相手の言葉を最初の attend_ms だけ鳴らす。
        two_thoughts なら、最初の考えを作業記憶に置いたまま、別の2つ目の考えが
        舞台で続くのを second_ms まで待ち、続けば2つの考えを1つのひと言にする（H11）。
        """
        th, c = self.th, self.cfg
        t, stable = 0, 0
        cur: set[int] = set()
        onset: dict[int, int] = {}
        base = self._bias()
        hold, hold_ms = None, 0
        if cue:
            hold, hold_ms = self._cue([th.index[w] for w in cue], c.answer_mv), 300
        elif c.attend_mv > 0 and self.heard:
            mv = c.attend_mv
            if c.parse:
                # 聞き慣れた言い方の文ほど、楽に意味を取れて強く注意を向けられる（H12）
                mv *= 0.5 + self.heard_fluency
            hold, hold_ms = self._cue(self.heard, mv), c.attend_ms
        avoid = set(self.heard) if (c.attend_mv > 0 and not cue) else set()
        if cue and avoid_cue:
            avoid = {th.index[w] for w in cue}
        clauses: list[list[int]] = []
        per = c.clause_words if c.two_thoughts else c.max_words
        limit = c.max_ms
        while t < limit:
            cnt = np.zeros(th.m, dtype=np.float32)
            for _ in range(c.win_ms):
                ext = base + hold if (hold is not None and t < hold_ms) else base
                _, sg = th.step(ext)
                if sg.any():
                    cnt += np.bincount(th.of_g[sg], minlength=th.m)
                t += 1
            hz = cnt / th.cfg.kg / c.win_ms * 1000
            now = set(np.flatnonzero(hz >= c.hz_on).tolist())
            for k in now - set(onset):
                onset[k] = t
            for k in set(onset) - now:
                onset.pop(k)
            overlap = len(now & cur) / max(len(now | cur), 1)
            if now and overlap >= 0.5:
                stable += c.win_ms
            else:
                stable, cur = 0, now
            # 相手の言葉に注意を向けて考えるときは、聞いた言葉をそのまま返さず、
            # そこから新しく思い浮かんだ言葉だけを口に出す（オウム返しをしない）。
            # これがないと、注意で鳴らした言葉がそのまま舞台に上がり、
            # 2体が同じ3語を言い合うだけになった（試作で確認）。
            if stable >= c.stable_ms and (cur - avoid):
                ids = sorted((cur | now) - avoid, key=lambda k: onset.get(k, t))[:per]
                clauses.append(ids)
                if not c.two_thoughts or len(clauses) >= 2:
                    break
                # 1つ目の考えは作業記憶に残し、同じ考えをもう一度言わないようにして2つ目を待つ
                avoid = avoid | set(ids)
                stable, cur = 0, set()
                limit = t + c.second_ms
        self.last_clauses = clauses
        self.last_said = [k for cl in clauses for k in cl]
        return [th.concepts[k] for k in self.last_said]

    def compose(self, context: list[str] | None = None) -> list[str]:
        """直前に考えた中身を、言語野で文にする（節ごとに並べ、2つあれば接続語でつなぐ）。"""
        L = self.lang
        L.last_frames = []
        cl = [[self.th.concepts[k] for k in ids] for ids in self.last_clauses] or [[]]
        if len(cl) == 1:
            return L.realize(cl[0], context)
        out = L.realize(cl[0], context)
        conn = self.choose_connective(self.last_clauses[0], self.last_clauses[1])
        if conn is not None:
            out.append(conn)
        out += L.realize(cl[1])
        return out

    # ---- 聞く ---------------------------------------------------------------
    def expect(self, words: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """聞いた言葉それぞれが、自分にとってどれだけ予想外か（0〜1）と、なじみの薄さ。

        予想：直前に自分が言った言葉と、同じひと言の中のほかの言葉から、
        自分の連想の結合でどれだけその言葉が思い浮かぶか（いちばん強い連想を、
        自分の結合の最大値で割る）。予想外 = 1 − 予想。
        なじみ：その言葉から出ているいちばん強い連想。合計にすると、学習中の
        ゆらぎで生じる弱い結合が全概念に少しずつ入るため、ほとんど差が出なかった。
        """
        th = self.th
        A = th.concept_assoc()
        amax = float(A.max())
        ids = [th.index[w] for w in words]
        ctx = set(self.last_said)
        surprise = np.ones(len(ids))
        if amax > 0:
            for j, k in enumerate(ids):
                c = [x for x in ctx | set(ids) if x != k]
                if c:
                    surprise[j] = 1.0 - float(A[c, k].max()) / amax
        fam = self.familiarity(A)
        return np.clip(surprise, 0.0, 1.0), fam[ids]

    def familiarity(self, A: np.ndarray | None = None) -> np.ndarray:
        A = self.th.concept_assoc() if A is None else A.copy()
        np.fill_diagonal(A, 0.0)
        return A.max(axis=1)

    def hear(self, words: list[str], from_other: bool = False, boost: float = 1.0,
             text: list[str] | None = None) -> None:
        """聞いたひと言を経験として覚える。

        同じひと言を何度も聞くと、そのたびに学習が弱まる（反復抑制・慣れ）。
        これがないと、言ったことを2体とも覚える → 同じことをまた言う → さらに覚える
        という正のフィードバックで、決まった4語の「口癖」が結合を独占し、
        ほかの考えが出なくなった（第1版の快不快つき会話で確認）。
        """
        if not words:
            return
        th, c = self.th, self.cfg
        lr0 = th.assoc.lr
        mult = boost
        if from_other:
            self.heard = [th.index[w] for w in words]
            if c.parse and text is not None:
                self.heard_fluency = self.lang.fluency(text)
            if c.curious or c.ask:
                sur, fam = self.expect(words)
                self.surprise_log.append(float(sur.mean()))
                if c.curious:
                    # 予想外の言葉ほど注意が向き、強く覚える（予測誤差による学習）
                    mult *= c.surprise_lo + (c.surprise_hi - c.surprise_lo) * float(sur.mean())
                if c.ask and not self.asked_last:
                    known = self.familiarity()
                    th_ = c.ask_rel * float(np.median(known))
                    unknown = [w for w, f in zip(words, fam) if f <= th_]
                    self.pending_ask = min(unknown, key=lambda w: known[th.index[w]]) if unknown else None
        th.assoc.lr = lr0 * mult
        if c.habituate:
            key = frozenset(words)
            f = self.familiar.get(key, 0.0)
            th.assoc.lr = lr0 * mult / (1.0 + f)
            d = np.exp(-1.0 / c.habit_tau)
            for k in list(self.familiar):
                self.familiar[k] *= d
                if self.familiar[k] < 0.05:
                    del self.familiar[k]
            self.familiar[key] = self.familiar.get(key, 0.0) + 1.0
        try:
            th.experience(words)
        finally:
            th.assoc.lr = lr0

    # ---- 返事を受けて快・不快 -------------------------------------------------
    def feel(self, reply: list[str], who: str | None = None) -> float:
        """自分のひと言への返事が、どれだけ「わかってもらえた」か（0〜1）。

        who は返事をした相手。予想より伝わった分だけ、その相手を好きになる（H14）。
        reward_grammar なら、予想より伝わった分だけ、さっきの言い方を強める（H12）。
        """
        if not self.last_said:
            return 0.0
        th = self.th
        A = th.concept_assoc()
        mine = set(self.last_said)
        for k in self.last_said:
            row = A[k]
            if row.max() > 0:
                mine |= set(np.argsort(-row)[:5].tolist())
        rid = [th.index[w] for w in reply]
        r = float(np.mean([k in mine for k in rid])) if rid else 0.0
        if self.cfg.value:
            delta = r - self.r_bar
            self.like *= 1.0 - self.cfg.like_decay
            for k in self.last_said:
                self.like[k] = np.clip(self.like[k] + self.cfg.eta_like * delta,
                                       -self.cfg.like_max, self.cfg.like_max)
        delta = r - self.r_bar
        if self.cfg.reward_grammar and self.last_text:
            self.lang.reinforce(self.last_text, delta, self.cfg.reward_k)
        if who is not None:
            lp = self.like_person.get(who, 0.0)
            self.like_person[who] = float(np.clip(lp + self.cfg.eta_person * delta, -1.0, 1.0))
            for k in self.like_person:
                self.like_person[k] *= 0.99
        a = 1.0 / self.cfg.tau_mood
        self.r_bar += a * (r - self.r_bar)
        self.mood = self.r_bar + self.body_mood
        self.mood_slow += (self.mood - self.mood_slow) / self.cfg.tau_mood_slow
        self.mood_log.append(self.mood)
        return r


    # ---- 夜：ひとりの時間（H15） ---------------------------------------------
    def night(self, day: list["Turn"], rng) -> list[tuple[list[str], list[str]]]:
        """その日に聞いた相手のひと言を思い返し、「何を伝えていたのか」を考える。

        1. その日に相手から聞いたひと言を night_n 個まで選ぶ（自分に向けられたものを優先）。
        2. そのひと言を皮質で鳴らしながらひとりで考え、ひと言には無かった言葉で
           舞台に上がったもの（＝自分なりの「言いたかったこと」）を読み取る。
        3. 聞いた言葉と読み取った言葉を、ひとつながりの経験として静かに覚え直す
           （学習率は半分）。言い方も、もう一度なぞって覚える。
        日中の会話（相手がいる）とは違い、返事も評価もない、ひとりで意味を考える時間。
        """
        heard = [t for t in day if t.speaker != self.name and t.kind != "ask" and t.words]
        if not heard:
            return []
        mine = [t for t in heard if t.addressee == self.name]
        pool = mine + [t for t in heard if t not in mine]
        pick = pool[: self.cfg.night_n] if mine else [heard[k] for k in
               rng.choice(len(heard), min(self.cfg.night_n, len(heard)), replace=False)]
        saved = (self.last_said, self.last_clauses, self.heard)
        self.heard = []
        out = []
        th = self.th
        lr0 = th.assoc.lr
        for t in pick:
            th.reset_activity()
            meant = self.speak(cue=t.words, avoid_cue=True)[:2]
            th.assoc.lr = lr0 * 0.5
            try:
                th.experience(list(t.words) + meant)
            finally:
                th.assoc.lr = lr0
            if t.text:
                self.lang.learn(t.text, gain=0.5)
            out.append((list(t.text or t.words), meant))
        self.last_said, self.last_clauses, self.heard = saved
        th.reset_activity()
        self.reflections += out
        return out


@dataclass
class Turn:
    speaker: str
    words: list[str]
    understood: float | None = None
    kind: str = "say"     # say＝ふつうのひと言 / ask＝聞き返し / answer＝聞き返しへの答え
    text: list[str] | None = None   # 助詞・接続語を含めて口に出した文（grammar=True のとき）
    addressee: str | None = None    # 話しかけた相手（choose_partner のとき。None は全員）
    mood: float | None = None       # 話したときの機嫌 − ふだんの機嫌（H16 の測定用）
    liking: float | None = None     # 話した言葉の好き嫌いの平均（H16 の測定用）


def converse(a: Agent, b: Agent, turns: int, on_turn=None,
             world=None, world_every: int = 2) -> list[Turn]:
    """a と b が交互に話す（group_converse の2体版）。

    world を渡すと、world_every ターンごとに2体とも外の世界で1つ経験をする。
    world(who, i) は who（0=a, 1=b）が i ターン目に経験する出来事（単語の列）を返す。
    2体に同じ出来事を返せば「同じ経験」、別々に選べば「別々の経験」になる。
    """
    return group_converse([a, b], turns, on_turn=on_turn, world=world, world_every=world_every)


def _say(sp: Agent, agents: list[Agent], t: Turn, context: list[str] | None,
         boost_for: Agent | None = None) -> None:
    """t を口に出し、全員（話し手も）に聞かせる。言語野は文の並びも覚える。

    t.addressee があるときは、その相手だけがしっかり聞き、ほかの個体は
    聞こえてくる程度（学習を3割）にしか覚えない（H14）。
    """
    words = t.words
    if sp.cfg.grammar and words:
        t.text = sp.compose(context) if t.kind == "say" else sp.lang.realize(words, context)
    else:
        t.text = list(words)
    sp.last_text = list(t.text) if t.kind == "say" else []
    ids = [sp.th.index[w] for w in words]
    for ag in agents:
        if ag is sp:
            if ag.cfg.self_learn:
                ag.hear(words)
            ag.learn_text(t.text, gain=0.3)
        else:
            near = t.addressee is None or t.addressee == ag.name
            g = 1.0 if near else 0.3
            ag.hear(words, from_other=near, text=t.text,
                    boost=(ag.cfg.surprise_hi if ag is boost_for else 1.0) * g)
            ag.learn_text(t.text, gain=g)
        ag.recent = (ag.recent + ids)[-24:]


def _pick_addressee(sp: Agent, agents: list[Agent], rng) -> Agent:
    others = [a for a in agents if a is not sp]
    v = np.array([sp.like_person.get(a.name, 0.0) for a in others])
    p = np.exp(sp.cfg.partner_beta * (v - v.max()))
    p = 0.9 * p / p.sum() + 0.1 / len(others)
    return others[int(rng.choice(len(others), p=p))]


def group_converse(agents: list[Agent], turns: int, on_turn=None,
                   world=None, world_every: int = 2, library=None,
                   day_len: int = 50, on_night=None, seed: int = 0) -> list[Turn]:
    """何体かが順番に話す。ひと言は話し手以外の全員に聞こえる。

    聞き返し（ask=True の個体）：前のひと言に知らない言葉があると、自分の番で
    その言葉だけを聞き返す。次の番は聞かれた相手が、その言葉を思い浮かべながら答える。
    聞き返した個体は答えを強めに（surprise_hi 倍で）覚える。

    choose_partner（H14）：話し手は好きな相手ほど選びやすい確率で話しかける相手を選ぶ。
    次は話しかけられた相手が返事をする（2割は別の個体が割り込む）。
    night（H15）：day_len ターンごとに夜が来て、各個体がその日の会話を思い返す。
    """
    n = len(agents)
    rng = np.random.default_rng(seed + 12345)
    choose = any(a.cfg.choose_partner for a in agents)
    log: list[Turn] = []
    idx = 0
    day_start = 0
    prev: tuple[Agent, Turn] | None = None
    answer_to: tuple[Agent, Agent, str] | None = None   # (答える個体, 聞いた個体, 言葉)
    for i in range(turns):
        if i > 0 and i % day_len == 0 and any(a.cfg.night for a in agents):
            for ag in agents:
                if ag.cfg.night:
                    r = ag.night(log[day_start:], rng)
                    if on_night:
                        on_night(i // day_len, ag, r)
            day_start = i
            prev, answer_to = None, None
        if world is not None and i % world_every == 0:
            for who, ag in enumerate(agents):
                ep = world(who, i)
                if ep:
                    ag.th.experience(ep)
        if library is not None:
            library.visit(agents, i)
        if answer_to is not None:
            sp, asker, w = answer_to
            ans = sp.speak(cue=[w])
            words = list(dict.fromkeys([w] + ans))[: sp.cfg.max_words]
            t = Turn(sp.name, words, kind="answer", addressee=asker.name if choose else None)
            _say(sp, agents, t, None, boost_for=asker)
            asker.pending_ask = None
            answer_to = None
            nxt = asker if choose else agents[(agents.index(sp) + 1) % n]
        else:
            sp = agents[idx]
            if sp.pending_ask and prev is not None and prev[0] is not sp:
                w = sp.pending_ask
                t = Turn(sp.name, [w], kind="ask", text=[w, "？"],
                         addressee=prev[0].name if choose else None)
                sp.asked_last = True
                answer_to = (prev[0], sp, w)
                nxt = prev[0]
            else:
                sp.asked_last = False
                words = sp.speak()
                t = Turn(sp.name, words)
                if sp.cfg.value and sp.last_said:
                    t.mood = float(sp.mood - sp.mood_slow)
                    t.liking = float(np.mean(sp.like[sp.last_said] - sp.like.mean()))
                if prev is not None and prev[1].kind == "say":
                    # 前の話し手が、自分のひと言への返事を受け取る
                    t.understood = prev[0].feel(words, who=sp.name)
                ctx = prev[1].words if (prev is not None and prev[1].kind == "say") else None
                if choose:
                    t.addressee = _pick_addressee(sp, agents, rng).name
                _say(sp, agents, t, ctx)
                if choose:
                    adr = next(a for a in agents if a.name == t.addressee)
                    others = [a for a in agents if a is not sp and a is not adr]
                    nxt = adr if (rng.random() < 0.8 or not others) else others[int(rng.integers(len(others)))]
                else:
                    nxt = agents[(idx + 1) % n]
        idx = agents.index(nxt)
        log.append(t)
        if on_turn:
            on_turn(i, t)
        prev = (sp, t)
    return log


def listen_to_tape(a: Agent, tape: list[Turn], on_turn=None) -> list[Turn]:
    """録音の会話の片方の声を聞かされる（対照）。

    聞く言葉は「会話」とほぼ同じだが、自分が何を言っても相手は変わらない。
    a は録音の偶数ターン（もう1体の声）を聞き、奇数ターンで自分が話す。
    """
    log: list[Turn] = []
    for i, rec in enumerate(tape):
        if i % 2 == 0:
            if i > 0:
                a.feel(rec.words)
            a.hear(rec.words)
            log.append(Turn("録音", rec.words))
        else:
            words = a.speak()
            if a.cfg.self_learn:
                a.hear(words)
            log.append(Turn(a.name, words))
        if on_turn:
            on_turn(i, log[-1])
    return log


def solo(a: Agent, turns: int, on_turn=None, world=None, world_every: int = 2) -> list[Turn]:
    """ひとりで話し、自分の声だけを聞いて育つ（対照）。world は converse と同じ。"""
    log: list[Turn] = []
    for i in range(turns):
        if world is not None and i % world_every == 0:
            ep = world(0, i)
            if ep:
                a.th.experience(ep)
        words = a.speak()
        a.hear(words)
        t = Turn(a.name, words)
        log.append(t)
        if on_turn:
            on_turn(i, t)
    return log
