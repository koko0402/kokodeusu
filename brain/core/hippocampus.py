"""海馬つきの脳（P2）：出来事を1回で覚え、眠っている間に皮質へ移す。

仮説 H5（相補的学習系, McClelland ら 1995 をもとにした仮説）
  ・海馬 H は学習が速い。出来事を1回聞いただけで、その中の概念どうしを強く結ぶ
  ・皮質 C は学習が遅い。1回聞いただけでは連想が少ししか育たない
  ・眠っている間、海馬は覚えた出来事を勝手に思い出す（リプレイ）。
    その活動が皮質に送られ、皮質の連想が少しずつ育つ
  ・翌朝、海馬の記憶が薄れても、皮質に移った分は残る

部品
  H : 概念ごとに kh 個の LIF。H の中の結合は経験で一気に育つ（学習率が高い）。
      全体に抑制がかかり、短期抑圧で1つの出来事が長く続かない。
  C ⇄ H : 同じ概念どうしが1対1でつながる
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.core.thinker import Thinker, ThinkerConfig
from brain.engine.lif import LIF, LIFParams
from brain.engine.projection import Projection


@dataclass
class HippoConfig:
    kh: int = 10
    lr: float = 0.3          # 皮質の約12倍の速さで覚える
    w_max: float = 3.0
    col_cap: float = 120.0
    w_ch: float = 2.0        # 皮質 → 海馬
    w_hc: float = 3.0        # 海馬 → 皮質
    w_self: float = 3.0
    g_inh: float = 0.4
    noise: float = 2.5
    noise_sleep: float = 6.0  # 眠っている間は海馬が興奮しやすくなり、勝手に再生が起きる
    gate_sleep: bool = False  # True: 睡眠中は海馬が再生している概念だけ皮質が学習する
    gate_tau: float = 20.0    # その「再生中」の印が残る時間（ms）
    gate_thr: float = 5.0     # 再生中とみなす強さ（1概念10細胞で、約25Hz以上）
    w_hg: float = 0.0         # 海馬 → 考えの舞台（起きている間）。0 でつながない
    nov_mv: float = 0.0       # 新しさの信号の強さ（mV）。0 で使わない
    nov_keep: float = 0.5     # 一晩で新しさが残る割合
    noise_rest: float = 7.0   # 起きてぼんやりしている間の海馬（覚醒時のリプレイ）。rest() で使う
    a_inc: float = 0.3
    u_std: float = 0.03
    tau_rec: float = 600.0


class MemoryBrain(Thinker):
    def __init__(self, concepts: list[str], cfg: ThinkerConfig | None = None,
                 hcfg: HippoConfig | None = None) -> None:
        super().__init__(concepts, cfg)
        self.hc = h = hcfg or HippoConfig()
        self.nh = self.m * h.kh
        self.of_h = np.repeat(np.arange(self.m), h.kh)
        self.H = LIF(self.nh, LIFParams(noise=h.noise, a_inc=h.a_inc, tau_a=300.0), rng=self.rng)
        mask = (self.of_h[:, None] != self.of_h[None, :]).astype(np.float32)
        self.hproj = Projection(self.nh, self.nh, plastic=True, rule="hebb", lr=h.lr,
                                w_max=h.w_max, col_cap=h.col_cap, tau_trace=self.cfg.tau_trace, mask=mask)
        self.res_h = np.ones(self.nh, dtype=np.float32)
        self.inh_h = 0.0
        self.hippo = True
        self.mode = "wake"
        # アセチルコリンの量（0〜1）。Hasselmo の説では、注意して起きているときに多く、
        # 皮質の再帰結合を弱めて海馬からの信号を優先させる。眠っているときは少ない。
        self.ach = 0.0   # wake / encode / sleep
        self.h_tr = np.zeros(self.m, dtype=np.float32)   # 概念ごとの海馬の最近の活動
        # 新しさ（仮説, Lisman & Grace 2005 の海馬-ドーパミン回路をもとに）：
        # 初めて出会った概念ほど強く印がつき、起きている間その概念の細胞を少し興奮させる。
        self.seen = np.zeros(self.m, dtype=np.float32)
        self.novelty = np.zeros(self.m, dtype=np.float32)

    def step(self, ext_c=0.0, learn: bool = False):
        c, h = self.cfg, self.hc
        mode = "encode" if learn else self.mode
        sc, sg, sh = self.C.spikes, self.G.spikes, self.H.spikes
        cnt_c = np.bincount(self.of_c[sc], minlength=self.m).astype(np.float32)
        cnt_g = np.bincount(self.of_g[sg], weights=self.res_g[sg], minlength=self.m).astype(np.float32)
        self.res_g[sg] -= c.u_std * self.res_g[sg]
        self.res_g += (1.0 - self.res_g) / c.tau_rec
        self.g_tr *= np.float32(0.95)
        self.g_tr += cnt_g
        cnt_h = np.bincount(self.of_h[sh], weights=self.res_h[sh], minlength=self.m).astype(np.float32)
        self.res_h[sh] -= h.u_std * self.res_h[sh]
        self.res_h += (1.0 - self.res_h) / h.tau_rec
        self.h_tr *= np.float32(np.exp(-1.0 / h.gate_tau))
        self.h_tr += cnt_h
        if getattr(self, "pair_u", 0.0) > 0 and self.mode == "wake":
            if getattr(self, "pair_R", None) is None:
                self.pair_R = np.ones((self.m, self.m), dtype=np.float32)
                self.pair_a = np.zeros(self.m, dtype=np.float32)
            self.pair_a *= np.float32(np.exp(-1.0 / 20.0))
            self.pair_a += cnt_c / self.cfg.k
            act = np.minimum(self.pair_a, 1.0)
            self.pair_R -= self.pair_u * np.outer(act, act) * self.pair_R
            self.pair_R += (1.0 - self.pair_R) / self.pair_tau
        if getattr(self, "std_u_c", 0.0) > 0:
            if getattr(self, "res_c", None) is None:
                self.res_c = np.ones(self.nc, dtype=np.float32)
            self.res_c[sc] -= self.std_u_c * self.res_c[sc]
            self.res_c += (1.0 - self.res_c) / self.std_tau_c
            ex = getattr(self, "std_exempt", None)
            if ex is not None:
                self.res_c[ex] = 1.0

        cur_c = c.w_self_c * cnt_c[self.of_c]
        if mode != "encode":
            # 覚えている最中と眠って移している最中以外は、連想の結合を通して信号を送る
            if mode != "sleep":
                # アセチルコリンが多い（注意して起きている）ほど、皮質の連想の信号は弱まる
                u_c = getattr(self, "std_u_c", 0.0)
                if getattr(self, "pair_u", 0.0) > 0 and mode == "wake":
                    # 仮説 H31：一緒に燃えている概念どうしの結合だけが一時的に疲れる（後ろの細胞も燃えているときだけ
                    # 伝達が細る、逆行性の抑圧に近いと推測）。かたまりの中で燃え合う力は弱まるが、
                    # 燃えている概念から、まだ燃えていない概念へ出る連想の道は疲れない
                    idx = np.flatnonzero(sc)
                    if idx.size:
                        R = self.pair_R[self.of_c[idx]][:, self.of_c]
                        a = (self.assoc.w[idx] * R).sum(axis=0)
                    else:
                        a = 0.0
                    cur_c = cur_c + (1.0 - self.ach) * a
                elif u_c > 0 and mode == "wake":
                    # 仮説 H30：皮質の連想の結合にも短期抑圧。燃え続けた概念の集団は、ほかの概念へ送る
                    # 信号が一時的に細る（伝達物質の枯渇、Tsodyks–Markram）。短い手がかりの思い出しには
                    # ほとんど効かず、同じ記憶が長く居座るのだけを弱める、という予想
                    idx = np.flatnonzero(sc)
                    a = (self.assoc.w[idx] * self.res_c[idx, None]).sum(axis=0) if idx.size else 0.0
                    cur_c = cur_c + (1.0 - self.ach) * a
                else:
                    cur_c = cur_c + (1.0 - self.ach) * self.assoc.propagate(sc)
        if self.workspace and self.loop:
            cur_c = cur_c + c.w_gc * cnt_g[self.of_c]
        if self.hippo:
            cur_c = cur_c + h.w_hc * cnt_h[self.of_c]
        if mode == "wake" and h.nov_mv > 0:
            cur_c = cur_c + h.nov_mv * self.novelty[self.of_c]
        self.C.receive(cur_c)
        if self.workspace:
            cur_g = c.w_self_g * cnt_g[self.of_g] + c.w_cg * cnt_c[self.of_g]
            if self.hippo and h.w_hg > 0:
                # 海馬も舞台に候補を出す処理系の1つ（グローバル・ワークスペース説）
                cur_g = cur_g + h.w_hg * cnt_h[self.of_g]
            if self.g_gain is not None:
                cur_g = cur_g * self.g_gain[self.of_g]
            self.G.receive(cur_g)
        if self.hippo:
            cur_h = h.w_self * cnt_h[self.of_h] + h.w_ch * cnt_c[self.of_h]
            if mode != "encode":
                cur_h = cur_h + self.hproj.propagate(sh)
            self.H.receive(cur_h)

        self.inh_c = self.inh_c * self._di + c.g_inh_c * sc.sum()
        self.inh_g = self.inh_g * self._di + c.g_inh_g * sg.sum()
        self.inh_h = self.inh_h * self._di + h.g_inh * sh.sum()
        if self.c_bias is not None:
            ext_c = ext_c + self.c_bias
        new_c = self.C.step(ext_c, self.inh_c, self.noise_scale)
        new_g = (self.G.step(0.0 if self.g_bias is None else self.g_bias, self.inh_g, self.noise_scale)
                 if self.workspace else np.zeros(self.ng, bool))
        new_h = self.H.step(0.0, self.inh_h, self.noise_scale) if self.hippo else np.zeros(self.nh, bool)
        if mode == "encode":
            self.assoc.learn(new_c, new_c)
            if self.hippo:
                self.hproj.learn(new_h, new_h)
        elif mode == "sleep" and h.gate_sleep:
            # 仮説：皮質の可塑性は海馬のリプル（再生）の間だけ開く。海馬が再生している
            # 概念の細胞だけ学習させ、皮質が勝手に燃えた組み合わせは覚えない。
            g = new_c & (self.h_tr[self.of_c] > h.gate_thr)
            self.assoc.learn(g, g)
        elif mode in ("sleep", "rehearse"):
            self.assoc.learn(new_c, new_c)   # 眠っている間の再生で皮質が育つ
        elif mode == "wake" and self.awake_lr > 0 and self.workspace:
            self._awake_learn(new_c)
        return new_c, new_g

    def experience(self, episode: list[str]) -> None:
        for w in episode:
            i = self.index[w]
            self.novelty[i] = max(self.novelty[i], 1.0 / (1.0 + self.seen[i]))
            self.seen[i] += 1
        super().experience(episode)
        # 出来事の区切りで海馬の活動を消す。消さないと、前の出来事の集団が
        # 燃え残って次の出来事とも結びつき、全部が1つの記憶に混ざってしまう。
        self.H.reset()
        self.res_h[:] = 1.0
        self.inh_h = 0.0
        self.hproj.x[:] = 0
        self.hproj.y[:] = 0

    # ---- 1日の流れ ---------------------------------------------------------
    def sleep(self, ms: int, interleave: bool = False, block_ms: int = 1000) -> list[int]:
        """眠る：考えの舞台を止め、海馬の自発的な再生に皮質を学習させる。

        interleave=True のときは、海馬の再生（今日の出来事）と、皮質が自分で
        昔の連想を再生する時間を block_ms ごとに交互にする（相補的学習系の
        「交互の再生」。新しい記憶だけを入れると古い記憶が弱まるのを防ぐ案）。
        """
        ws, self.workspace, self.mode = self.workspace, False, "sleep"
        if getattr(self, "pair_R", None) is not None:
            self.pair_R[:] = 1.0   # H31：眠ると疲れは抜ける
        nz, self.H.p.noise = self.H.p.noise, self.hc.noise_sleep
        replayed = np.zeros(self.m)
        hip = self.hippo
        for t in range(ms):
            if interleave:
                cortical = (t // block_ms) % 2 == 1
                if cortical and self.mode == "sleep":
                    self.mode, self.hippo = "rehearse", False
                    self.H.reset()
                elif not cortical and self.mode == "rehearse":
                    self.mode, self.hippo = "sleep", hip
                    self.C.reset()
            self.step()
            if self.H.spikes.any():
                replayed += np.bincount(self.of_h[self.H.spikes], minlength=self.m)
        self.workspace, self.mode, self.hippo = ws, "wake", hip
        self.H.p.noise = nz
        self.novelty *= self.hc.nov_keep
        self.assoc.x[:] = 0
        self.assoc.y[:] = 0
        return replayed

    def rest(self, on: bool = True) -> None:
        """起きたまま、ぼんやり考えている状態にする（または戻す）。

        仮説：起きて休んでいる間にも海馬は最近の出来事を短く再生する（awake replay）。
        その再生が皮質を通して考えの舞台に届き、今日あったことが独り言に混ざる。
        """
        self.H.p.noise = self.hc.noise_rest if on else self.hc.noise

    def forget_hippocampus(self) -> None:
        """海馬の記憶を消す（数日たって薄れた、または新しい出来事で上書きされた状態）。"""
        self.hproj.w[:] = 0

    def recall(self, cue: str | list[str], cue_ms: int = 150, after_ms: int = 300, ach: float | None = None) -> np.ndarray:
        """手がかりの概念（1つ、または複数）を外から押して、皮質でほかの概念がどれだけ発火したかを返す。"""
        ws, self.workspace = self.workspace, False
        old_ach = self.ach
        if ach is not None:
            self.ach = ach
        self.reset_activity()
        self.H.reset()
        self.res_h[:] = 1
        cues = [cue] if isinstance(cue, str) else cue
        on = np.isin(self.of_c, [self.index[w] for w in cues])
        ext = np.where(on, self.cfg.drive_mv, 0.0).astype(np.float32)
        act = np.zeros(self.m)
        for t in range(cue_ms + after_ms):
            sc, _ = self.step(ext if t < cue_ms else 0.0)
            if sc.any():
                act += np.bincount(self.of_c[sc], minlength=self.m)
        self.workspace = ws
        self.ach = old_ach
        self.reset_activity()
        return act
