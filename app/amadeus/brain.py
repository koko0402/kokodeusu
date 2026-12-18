"""ことばを覚えるスパイキング回路。

しくみの全体像（くわしくは README）

  ・ことば1つ = ニューロン K 個のまとまり（細胞集団）
      初めて聞いたことばには、空いているニューロンからランダムに K 個を割り当てる
  ・主回路（N 個の LIF ニューロン）
      ことばの集団どうしを結ぶ「順番の結合」W を持つ。STDP で学習する
      → 「A のあとに B が来た」を覚える
  ・作業記憶（N 個の LIF ニューロン）
      相手の言ったことばを、返事をしている間ずっと発火して保持する
      作業記憶 → 主回路 の「文脈の結合」Wc はヘッブ則で学習する
      → 「この話題のときはこのことばを使う」を覚える
  ・返事を作るとき
      文脈の結合で候補のことばに下地の電流が入り、順番の結合で次のことばが決まる
      いちばん多く発火した集団のことばを口に出し、それをまた回路に聞かせる
  ・報酬（ほめる / 叱る）
      返事を作っている間の STDP をいったん適格度トレースにためておき、
      報酬が来たら結合に反映する（第1版のエサ探しと同じ R-STDP）
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

END = "<終>"      # 返事の終わり
START = "<話す>"  # 自分の番が来たときに発火する集団（言い始めの合図）
SILENCE = "<沈黙>"  # 誰にも話しかけられていない、という状態
SPECIAL = (END, START, SILENCE)



@dataclass
class BrainConfig:
    n: int = 3000                # 主回路・作業記憶それぞれのニューロン数
    k: int = 12                  # ことば1つに割り当てるニューロン数
    dt: float = 1.0
    tau_m: float = 10.0          # 膜の時定数 [ms]
    v_th: float = 15.0           # しきい値（静止電位からの高さ, mV）
    t_ref: float = 2.0
    tau_adapt: float = 150.0     # 発火順応（同じことばを繰り返さないしくみ）
    adapt_inc: float = 3.0
    g_inh: float = 0.8           # 全体抑制の強さ（発火1回あたり, mV）
    tau_inh: float = 3.0
    # 順番の結合（STDP）
    w_max: float = 1.0
    a_plus: float = 0.3
    a_minus: float = 0.05
    tau_stdp: float = 10.0
    # 文脈の結合（ヘッブ則）
    wc_max: float = 1.0
    a_ctx: float = 0.1
    wc_col_cap: float = 15.0     # 1ニューロンが受け取る文脈の結合の合計の上限（恒常性）
    tau_ctx_trace: float = 4.0
    # 発話のタイミング
    speak_ms: int = 8            # 1語を口に出す（集団を強く駆動する）時間
    listen_ms: int = 6           # 次のことばを待つ時間
    drive_mv: float = 120.0      # 口に出すときの駆動の強さ
    ctx_drive_mv: float = 22.0   # 作業記憶を保つ駆動の強さ
    ctx_onset: float = 10.0      # 聞き終わった直後は作業記憶が特に強く発火する（立ち上がり）
    tau_onset: float = 6.0
    go_mv: float = 10.0          # 「自分の番だ」という合図。全員を少しだけ興奮させる
    go_ms: int = 10
    emotion_gain: float = 1.5    # 感情による増幅の強さ（印が最大のニューロンで文脈の入力が2.5倍）
    tag_rate: float = 0.3        # 感情の印のつきやすさ
    silence_gain: float = 1.0
    go_tries: int = 4            # 合図を強めながら待つ回数
    go_ramp_mv: float = 1.5
    noise_mv: float = 2.0        # ゆらぎ（気分で変わる）
    min_score: float = 0.25      # 1ニューロンあたりこれだけ発火しないと「言えない」
    max_len: int = 16
    lr_reward: float = 0.6       # 報酬で結合を変える強さ
    seed: int = 0


class Brain:
    def __init__(self, cfg: BrainConfig | None = None) -> None:
        self.cfg = cfg or BrainConfig()
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        self.vocab: list[str] = []
        self.assembly: dict[str, np.ndarray] = {}
        self.usage = np.zeros(c.n, dtype=np.int32)  # 各ニューロンがいくつのことばに使われているか

        self.W = np.zeros((c.n, c.n), dtype=np.float32)    # 主回路 → 主回路（順番）
        self.Wc = np.zeros((c.n, c.n), dtype=np.float32)   # 作業記憶 → 主回路（文脈）
        self.E = np.zeros_like(self.W)                     # 適格度トレース
        self.Ec = np.zeros_like(self.Wc)
        self.mood = 0.0                                    # 報酬の移動平均（ドーパミンのつもり）
        self.emotion_tags: dict[str, np.ndarray] = {}      # 感情ごとの「よく使う言葉」の印
        self.episodes: list[tuple[list[str], list[str]]] = []  # うまくいったやりとり（睡眠で再生）
        self.stats = {"heard": 0, "spoken": 0, "taught": 0, "praised": 0, "scolded": 0}
        self._reset_state()
        for t in SPECIAL:
            self._ensure(t)

    # ---- 状態 ---------------------------------------------------------------
    def _reset_state(self) -> None:
        n = self.cfg.n
        self.v = np.zeros(n)
        self.i_syn = np.zeros(n)
        self.adapt = np.zeros(n)
        self.ref = np.zeros(n)
        self.inh = 0.0
        self.x = np.zeros(n)        # 主回路の発火の余韻（STDP 用）
        self.y = np.zeros(n)
        self.vc = np.zeros(n)
        self.xc = np.zeros(n)       # 作業記憶の発火の余韻
        self.ctx_drive = np.zeros(n)
        self.ctx_t = 0.0
        self.gain = None
        self.bias_mv = 0.0  # 話そうとする構え [mV]（独り言のときだけ）
        self.tgain = None   # 考えによる増幅（順番の結合の入力に掛ける。thought_mode='sequence' のとき）

    def _ensure(self, token: str) -> np.ndarray:
        if token not in self.assembly:
            # 使われていないニューロンを優先して割り当てる（重なりを減らす）
            noise = self.rng.random(self.cfg.n)
            idx = np.argsort(self.usage + noise)[: self.cfg.k]
            self.usage[idx] += 1
            self.assembly[token] = np.sort(idx)
            self.vocab.append(token)
            self._table = None
        return self.assembly[token]

    def _token_table(self) -> np.ndarray:
        if getattr(self, "_table", None) is None:
            self._table = np.array([self.assembly[t] for t in self.vocab])
        return self._table

    # ---- 1ミリ秒ぶん回路を動かす -------------------------------------------
    def _step(self, ext: np.ndarray, mode: str, noise: float) -> np.ndarray:
        c = self.cfg
        dt = c.dt

        # 作業記憶：保持していることばの集団だけが発火し続ける
        drive_c = self.ctx_drive * (1.0 + c.ctx_onset * np.exp(-self.ctx_t / c.tau_onset))
        self.ctx_t += dt
        self.vc += (-self.vc + drive_c) * dt / c.tau_m
        spk_c = self.vc >= c.v_th
        self.vc[spk_c] = 0.0

        # 主回路
        if self.bias_mv:
            ext = ext + self.bias_mv   # 話そうとする構え（独り言のとき、全体を少しだけ持ち上げる）
        if noise > 0:
            ext = ext + self.rng.normal(0, noise, c.n)
        active = self.ref <= 0
        dv = (-self.v + ext - self.adapt) * dt / c.tau_m
        # 前のステップで届いたスパイクは、そのまま膜電位を押し上げる（デルタ型シナプス）。
        # 抑制性ニューロンの集まり（全体抑制）は、全員の膜電位を一様に押し下げる
        self.v = np.where(active, self.v + dv + self.i_syn - self.inh, self.v)
        np.maximum(self.v, -10.0, out=self.v)
        spk = active & (self.v >= c.v_th)
        if mode == "learn":
            # 聞いている最中は、聞こえている言葉に注意が向き、勝手に浮かんだ連想は抑えられる。
            # これがないと「思い浮かんだだけの別の返事」まで今の文脈や感情と結びついてしまう（実験で確認）
            spk &= ext >= c.drive_mv * 0.5
        self.v[spk] = 0.0
        self.ref[spk] = c.t_ref
        self.ref = np.maximum(self.ref - dt, 0)
        self.adapt *= np.exp(-dt / c.tau_adapt)
        self.adapt[spk] += c.adapt_inc

        # 全体抑制：外から駆動されていないのに発火したニューロンの数に比例して強まる。
        # いちばん早く発火した集団が他を黙らせる「早い者勝ち」の競争になる
        n_free = int((spk & (ext < c.drive_mv * 0.5)).sum())
        self.inh = self.inh * np.exp(-dt / c.tau_inh) + c.g_inh * n_free

        # シナプス入力（発火した前ニューロンの行だけ足せばよい）
        self.i_syn = np.zeros(c.n)
        pre = np.flatnonzero(spk)
        prec = np.flatnonzero(spk_c)
        if pre.size:
            seq_in = self.W[pre].sum(axis=0)
            if self.tgain is not None:
                # 考えによる増幅を「順番の結合からの入力」に掛ける（文を作るとき）。
                # 次に来られる言葉の中から、いま考えている言葉が選ばれやすくなる。
                # 語順そのもの（どの言葉の次に何が来られるか）は変えない
                seq_in = seq_in * self.tgain
            self.i_syn += seq_in
        if prec.size:
            ctx_in = self.Wc[prec].sum(axis=0)
            if self.gain is not None:
                # 感情による増幅：その感情のときによく使った言葉のニューロンほど、
                # 「文脈からの入力」が大きく効く。文脈に合わない言葉は増幅されないので割り込まない
                # （仮説：神経修飾物質は入力を足すのではなく、効き方を掛け算で変える）
                ctx_in = ctx_in * self.gain
            self.i_syn += ctx_in

        # 余韻（トレース）
        decay = np.exp(-dt / c.tau_stdp)
        self.x *= decay
        self.y *= decay
        self.xc *= np.exp(-dt / c.tau_ctx_trace)

        if mode == "learn" and pre.size:
            # STDP：後が発火 → 直前に発火していた前との結合を強める。
            # 上限に近い結合ほど伸びにくくする（ソフトな上限）ので、何度聞いても飽和しにくい
            xp = self.x.astype(np.float32)[:, None]
            col = self.W[:, pre]
            self.W[:, pre] = col + c.a_plus * xp * (1.0 - col / c.w_max)
            # 前が発火 → 直前に発火していた後との結合を弱める（強い結合ほど大きく弱まる）
            row = self.W[pre, :]
            self.W[pre, :] = row - c.a_minus * self.y.astype(np.float32)[None, :] * (row / c.w_max)
            np.clip(self.W, 0, c.w_max, out=self.W)
            # 文脈：作業記憶で発火中のニューロン → いま発火した主回路のニューロン（ヘッブ則）
            if self.xc.any():
                colc = self.Wc[:, pre]
                self.Wc[:, pre] = colc + c.a_ctx * self.xc.astype(np.float32)[:, None] * (1.0 - colc / c.wc_max)
                self._cap_context(pre)
        elif mode == "trace" and pre.size:
            # 返事を作っている最中は結合を直接変えず、適格度トレースにためておく
            self.E[:, pre] += c.a_plus * self.x.astype(np.float32)[:, None]
            self.E[pre, :] -= c.a_minus * self.y.astype(np.float32)[None, :]
            if self.xc.any():
                self.Ec[:, pre] += c.a_ctx * self.xc.astype(np.float32)[:, None]

        self.x[spk] += 1.0
        self.y[spk] += 1.0
        self.xc[spk_c] += 1.0
        return spk

    def _cap_context(self, cols: np.ndarray | None = None) -> None:
        c = self.cfg
        if cols is None:
            np.clip(self.Wc, 0, c.wc_max, out=self.Wc)
            cols = np.arange(c.n)
        else:
            self.Wc[:, cols] = np.clip(self.Wc[:, cols], 0, c.wc_max)
        total = self.Wc[:, cols].sum(axis=0)
        over = total > c.wc_col_cap
        if over.any():
            sel = cols[over]
            self.Wc[:, sel] *= (c.wc_col_cap / total[over])[None, :]

    def _tag_emotion(self, emotion: str, tokens: list[str]) -> None:
        """その感情のときに使った言葉のニューロンに「感情の印」をつける。"""
        c = self.cfg
        tag = self.emotion_tags.setdefault(emotion, np.zeros(c.n, dtype=np.float32))
        for t in tokens:
            idx = self.assembly[t]
            tag[idx] += c.tag_rate * (1.0 - tag[idx])

    def _emotion_gain(self, emotion: str | None) -> np.ndarray | None:
        if not emotion or emotion not in self.emotion_tags:
            return None
        return 1.0 + self.cfg.emotion_gain * self.emotion_tags[emotion]

    def _present(self, token: str, mode: str, noise: float = 0.0) -> np.ndarray:
        """ことばを1つ聞かせる（その集団を強く駆動する）。発火数を返す。"""
        c = self.cfg
        idx = self._ensure(token)
        ext = np.zeros(c.n)
        ext[idx] = c.drive_mv
        # 早く発火したものほど重く数える（早い者勝ちの競争を、同点のときにも反映する）
        total = c.speak_ms + c.listen_ms
        counts = np.zeros(c.n)
        for t in range(c.speak_ms):
            counts += self._step(ext, mode, noise) * (1.0 + 0.05 * (total - t))
        zero = np.zeros(c.n)
        for t in range(c.speak_ms, total):
            counts += self._step(zero, mode, noise) * (1.0 + 0.05 * (total - t))
        if mode == "learn":
            # 同じ集団の中どうしの結合は持たせない（自分で自分を延々と発火させないための簡略化）
            self.W[np.ix_(idx, idx)] = 0
        return counts

    def _load_context(self, tokens: list[str], emotion: str | None = None) -> None:
        # 聞く番から話す番への切り替え。主回路の順応と、STDPの余韻はいったん消える（簡略化）。
        # 余韻を消さないと「相手の最後の言葉 → 自分の最初の言葉」が順番の結合で直結してしまい、
        # 文脈や感情より、直前に聞いた1語だけで返事が決まってしまう（実験で確認）
        self.adapt[:] = 0
        self.x[:] = 0
        self.y[:] = 0
        self.ctx_drive[:] = 0
        self.ctx_t = 0.0
        for t in tokens:
            if t in self.assembly and t not in SPECIAL:
                self.ctx_drive[self.assembly[t]] = self.cfg.ctx_drive_mv
        if not tokens:
            # 何も聞いていない（自分から話しかける）ときは「沈黙」が文脈になる
            self.ctx_drive[self._ensure(SILENCE)] = self.cfg.ctx_drive_mv * self.cfg.silence_gain


    # ---- 外から使う操作 -----------------------------------------------------
    def hear(self, tokens: list[str], learn: bool = True) -> None:
        """相手の発話を聞く。聞いた順番そのものも覚える。"""
        self._reset_state()
        mode = "learn" if learn else "none"
        for t in tokens:
            self._present(t, mode)
        self.stats["heard"] += 1

    def teach(self, heard: list[str], reply: list[str], emotion: str | None = None,
              store: bool = True, end_context: bool = True) -> None:
        """「こう言われたら、こう返す」を1回体験させる。emotion はそのときの感情。

        end_context=False のときは、「終わり」の集団を文脈と結びつけない（語順の「最後の言葉 → 終わり」は覚える）。
        独り言の合図のように、たくさんの文に共通する文脈が「終わり」の受け取れる文脈の結合（上限つき）を
        独り占めすると、ほかの会話で返事が終わらなくなるため（実験で確認）。
        """
        self.hear(heard)
        self._load_context(heard, emotion)
        self._present(START, "learn")
        for t in reply:
            self._present(t, "learn")
        if not end_context:
            self.ctx_drive[:] = 0
            self.vc[:] = 0
            self.xc[:] = 0
        self._present(END, "learn")
        if emotion:
            self._tag_emotion(emotion, reply + [END])
        self._reset_state()
        self.stats["taught"] += 1
        if store:
            self.episodes.append((list(heard), list(reply), emotion or ""))
            self.episodes = self.episodes[-300:]

    def learn_sequence(self, tokens: list[str]) -> None:
        """聞いた文脈と結びつけずに、ことばの並びだけを覚える（独り言の文）。

        ふつうの teach() では、合図（「<思う>」など）の文脈がすべての独り言の文とつながる。
        すると「終わり」の集団が受け取る文脈の結合（上限つき）を合図が独り占めし、
        ほかの会話で返事が終わらなくなった（実験で確認）。独り言は聞いたことへの返事ではなく、
        考えの舞台から始まるものなので、順番の結合 W だけを育てる。
        """
        self._reset_state()
        self._load_context([])
        self.ctx_drive[:] = 0          # 作業記憶は空のまま（文脈の結合は変わらない）
        for t in tokens:
            self._present(t, "learn")
        self._present(END, "learn")
        self._reset_state()
        self.stats["taught"] += 1

    def thought_gain(self, words: list[str], strength: float) -> np.ndarray | None:
        """いま考えている言葉のニューロンほど、文脈からの入力が強く効くようにする。

        感情の印と同じく、足すのではなく掛け算で効かせる（仮説）。
        文脈に合わない言葉は増幅されないので、関係のない返事には割り込まない。
        """
        # 「……風。」のように句読点がくっついたことばも、同じ概念のことばとして扱う
        want = set(words)
        idx = [a for t, a in self.assembly.items() if t.strip("。、!?….") in want]
        if not idx or strength <= 0:
            return None
        g = np.ones(self.cfg.n)
        g[np.concatenate(idx)] += strength
        return g

    def respond(self, heard: list[str], emotion: str | None = None,
                arousal: float | None = None,
                thought: np.ndarray | None = None,
                thought_mode: str = "context",
                prefix: list[str] | None = None,
                context: bool = True, bias_mv: float = 0.0) -> tuple[list[str], list[float]]:
        """返事を作る。heard が空なら、自分から話しかける（感情だけを手がかりにする）。"""
        c = self.cfg
        self.hear(heard)
        self.E[:] = 0
        self.Ec[:] = 0
        if arousal is None:
            noise = c.noise_mv * (1.0 - 0.5 * self.mood)
        else:
            noise = c.noise_mv * (0.6 + 0.8 * arousal)   # 興奮しているほど、思いがけない言葉が出やすい
        table = self._token_table()
        hidden = np.array([t.startswith("<") and t != END for t in self.vocab])
        end_id = self.vocab.index(END)

        # 聞いた内容を作業記憶に載せ、「自分の番」の合図で全体を少し興奮させる。
        # 文脈の結合で下地ができていることばが、いちばん先に発火する
        self._load_context(heard, emotion)
        if not context:
            self.ctx_drive[:] = 0      # 独り言：聞いたことの文脈なしに、考えと語順だけで話す
        self.bias_mv = bias_mv
        self.gain = self._emotion_gain(emotion)
        if thought is not None and thought_mode == "context":
            # 文脈の入力だけに掛ける（「何考えてるの?」に1語で答えるとき）
            self.gain = thought if self.gain is None else self.gain * thought
        elif thought is not None:
            # 順番の入力に掛ける（文を作るとき。語順は順番の結合で決まり、中身は考えで決まる）
            self.tgain = thought
        # 「話す」集団を発火させる。そこからの順番の結合（言い始めの言葉の候補）と、
        # 作業記憶からの文脈の結合が重なったところが、最初に発火する
        counts = self._present(START, "trace", noise)
        # それでも何も発火しなければ、全体への合図を少しずつ強める（言葉が出るまで少しずつ力む）
        for extra in range(c.go_tries):
            sc = counts[table].mean(axis=1)
            sc[hidden] = 0
            sc[end_id] = 0
            if sc.max() >= c.min_score:
                break
            go = np.full(c.n, c.go_mv + c.go_ramp_mv * extra)
            for t in range(c.go_ms):
                counts += self._step(go, "trace", noise) * (1.0 + 0.05 * (c.go_ms - t))
            sc = counts[table].mean(axis=1)
            sc[hidden] = 0
            sc[end_id] = 0
            if sc.max() >= c.min_score:
                break

        out, conf = [], []
        self.last_thoughts = []   # 各時点で発火していた候補（「考え」の表示用）
        spoken_recent: list[int] = []
        # 言い始めを決めてから話す（独り言の「話題」）。話題のことばを口に出し、その続きを回路が作る。
        # 言い始めの瞬間は、文脈から全部の言葉に同時に入力が届いて同点になり、
        # 考えで増幅しても最初の一語を選び分けられなかったため（実験で確認）
        for w in prefix or []:
            if w in self.assembly:
                out.append(w)
                conf.append(1.0)
                spoken_recent.append(self.vocab.index(w))
                counts = self._present(w, "trace", noise)
        for _ in range(c.max_len):
            score = counts[table].mean(axis=1).astype(float)
            score[hidden] = -1                  # 感情の集団は口に出さない
            for j in spoken_recent:
                score[j] = -1                   # 同じ返事の中で同じことばは繰り返さない
            if not out:
                score[end_id] = -1              # 最初の一語で「終わり」は選ばない
            best = int(np.argmax(score))
            top = np.argsort(-score)[:4]
            self.last_thoughts.append([(self.vocab[j], float(score[j])) for j in top if score[j] > 0])
            if score[best] < c.min_score:
                break
            word = self.vocab[best]
            if word == END:
                break
            out.append(word)
            conf.append(float(score[best]))
            spoken_recent.append(best)
            counts = self._present(word, "trace", noise)   # 自分の声を自分で聞く

        self._last = (list(heard), list(out), emotion or "")
        self.gain = None
        self.tgain = None
        self.bias_mv = 0.0
        self._reset_state()
        self.stats["spoken"] += 1
        return out, conf

    def reward(self, r: float) -> None:
        """直前の返事に報酬を与える（+1 ほめる / -1 叱る）。"""
        c = self.cfg
        signal = r - 0.5 * self.mood                       # 期待との差で学ぶ
        self.W += c.lr_reward * signal * self.E
        self.Wc += c.lr_reward * signal * self.Ec
        np.clip(self.W, 0, c.w_max, out=self.W)
        self._cap_context()
        self.E[:] = 0
        self.Ec[:] = 0
        self.mood += 0.3 * (r - self.mood)
        if r > 0:
            self.stats["praised"] += 1
            last = getattr(self, "_last", None)
            if last and last[1]:
                self.episodes.append(last)
        else:
            self.stats["scolded"] += 1

    def sleep(self, rounds: int = 2, prune: float = 0.08) -> dict:
        """睡眠：覚えたやりとりを再生して定着させ、弱い結合を刈り込む。"""
        replayed = 0
        for _ in range(rounds):
            order = self.rng.permutation(len(self.episodes))
            for i in order:
                h, r, e = self.episodes[i]
                self.teach(h, r, store=False, emotion=e or None)
                self.stats["taught"] -= 1
                replayed += 1
        # シナプスの刈り込み：全体を少し弱め、ほぼ使っていない結合は 0 にする
        before = int((self.W > 0).sum())
        self.W *= 0.9
        self.W[self.W < prune] = 0
        self.Wc *= 0.9
        self.Wc[self.Wc < prune * self.cfg.wc_max / self.cfg.w_max] = 0
        after = int((self.W > 0).sum())
        self.mood *= 0.5
        return {"replayed": replayed, "pruned": before - after}

    def associations(self, token: str, top: int = 6) -> tuple[list, list]:
        """あることばのあとに続きやすいことば・その話題で出やすいことば。"""
        if token not in self.assembly:
            return [], []
        src = self.assembly[token]
        table = self._token_table()
        nxt = self.W[src].sum(axis=0)[table].mean(axis=1)
        ctx = self.Wc[src].sum(axis=0)[table].mean(axis=1)
        def rank(v):
            order = np.argsort(-v)
            return [(self.vocab[j], float(v[j])) for j in order
                    if v[j] > 0 and self.vocab[j] != token and not self.vocab[j].startswith("<")][:top]
        return rank(nxt), rank(ctx)

    def summary(self) -> dict:
        return {
            "vocab": sum(not t.startswith("<") for t in self.vocab),
            "synapses": int((self.W > 0.05).sum() + (self.Wc > 0.004).sum()),
            "episodes": len(self.episodes),
            "mood": self.mood,
            **self.stats,
        }

    # ---- 保存と読み込み -----------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            W=self.W, Wc=self.Wc, usage=self.usage,
            vocab=np.array(self.vocab, dtype=object),
            assemblies=np.array([self.assembly[t] for t in self.vocab]),
            mood=self.mood,
            emo_names=np.array(list(self.emotion_tags), dtype=object),
            emo_tags=np.array(list(self.emotion_tags.values())) if self.emotion_tags else np.zeros((0, self.cfg.n)),
            episodes=np.array([["\t".join(h), "\t".join(r), e] for h, r, e in self.episodes] or np.empty((0, 3)), dtype=object),
            stats=np.array(list(self.stats.items()), dtype=object),
            config=np.array(list(asdict(self.cfg).items()), dtype=object),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Brain":
        d = np.load(path, allow_pickle=True)
        fields = BrainConfig.__dataclass_fields__
        cfg = BrainConfig(**{k: v for k, v in d["config"] if k in fields})
        b = cls(cfg)
        b.W, b.Wc = d["W"], d["Wc"]
        b.E, b.Ec = np.zeros_like(b.W), np.zeros_like(b.Wc)
        b.usage = d["usage"]
        b.vocab = list(d["vocab"])
        b.assembly = {t: a for t, a in zip(b.vocab, d["assemblies"])}
        b._table = None
        b.mood = float(d["mood"])
        if "emo_names" in d:
            b.emotion_tags = {str(k): v.astype(np.float32) for k, v in zip(d["emo_names"], d["emo_tags"])}
        b.episodes = []
        for row in d["episodes"]:
            h, r = row[0], row[1]
            e = row[2] if len(row) > 2 else ""
            sep = "\t" if "\t" in h + r else " "
            b.episodes.append((h.split(sep) if h else [], r.split(sep) if r else [], e))
        b.stats.update({k: int(v) for k, v in d["stats"]})
        return b
