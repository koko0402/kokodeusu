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

    def step(self, ext_c=0.0, learn: bool = False):
        c, h = self.cfg, self.hc
        mode = "encode" if learn else self.mode
        sc, sg, sh = self.C.spikes, self.G.spikes, self.H.spikes
        cnt_c = np.bincount(self.of_c[sc], minlength=self.m).astype(np.float32)
        cnt_g = np.bincount(self.of_g[sg], weights=self.res_g[sg], minlength=self.m).astype(np.float32)
        self.res_g[sg] -= c.u_std * self.res_g[sg]
        self.res_g += (1.0 - self.res_g) / c.tau_rec
        cnt_h = np.bincount(self.of_h[sh], weights=self.res_h[sh], minlength=self.m).astype(np.float32)
        self.res_h[sh] -= h.u_std * self.res_h[sh]
        self.res_h += (1.0 - self.res_h) / h.tau_rec

        cur_c = c.w_self_c * cnt_c[self.of_c]
        if mode != "encode":
            # 覚えている最中と眠って移している最中以外は、連想の結合を通して信号を送る
            if mode != "sleep":
                # アセチルコリンが多い（注意して起きている）ほど、皮質の連想の信号は弱まる
                cur_c = cur_c + (1.0 - self.ach) * self.assoc.propagate(sc)
        if self.workspace and self.loop:
            cur_c = cur_c + c.w_gc * cnt_g[self.of_c]
        if self.hippo:
            cur_c = cur_c + h.w_hc * cnt_h[self.of_c]
        self.C.receive(cur_c)
        if self.workspace:
            self.G.receive(c.w_self_g * cnt_g[self.of_g] + c.w_cg * cnt_c[self.of_g])
        if self.hippo:
            cur_h = h.w_self * cnt_h[self.of_h] + h.w_ch * cnt_c[self.of_h]
            if mode != "encode":
                cur_h = cur_h + self.hproj.propagate(sh)
            self.H.receive(cur_h)

        self.inh_c = self.inh_c * self._di + c.g_inh_c * sc.sum()
        self.inh_g = self.inh_g * self._di + c.g_inh_g * sg.sum()
        self.inh_h = self.inh_h * self._di + h.g_inh * sh.sum()
        new_c = self.C.step(ext_c, self.inh_c, self.noise_scale)
        new_g = self.G.step(0.0, self.inh_g, self.noise_scale) if self.workspace else np.zeros(self.ng, bool)
        new_h = self.H.step(0.0, self.inh_h, self.noise_scale) if self.hippo else np.zeros(self.nh, bool)
        if mode == "encode":
            self.assoc.learn(new_c, new_c)
            if self.hippo:
                self.hproj.learn(new_h, new_h)
        elif mode in ("sleep", "rehearse"):
            self.assoc.learn(new_c, new_c)   # 眠っている間の再生で皮質が育つ
        return new_c, new_g

    def experience(self, episode: list[str]) -> None:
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
        self.assoc.x[:] = 0
        self.assoc.y[:] = 0
        return replayed

    def forget_hippocampus(self) -> None:
        """海馬の記憶を消す（数日たって薄れた、または新しい出来事で上書きされた状態）。"""
        self.hproj.w[:] = 0

    def recall(self, cue: str, cue_ms: int = 150, after_ms: int = 300, ach: float | None = None) -> np.ndarray:
        """手がかりの概念を外から押して、皮質でほかの概念がどれだけ発火したかを返す。"""
        ws, self.workspace = self.workspace, False
        old_ach = self.ach
        if ach is not None:
            self.ach = ach
        self.reset_activity()
        self.H.reset()
        self.res_h[:] = 1
        ext = np.where(self.of_c == self.index[cue], self.cfg.drive_mv, 0.0).astype(np.float32)
        act = np.zeros(self.m)
        for t in range(cue_ms + after_ms):
            sc, _ = self.step(ext if t < cue_ms else 0.0)
            if sc.any():
                act += np.bincount(self.of_c[sc], minlength=self.m)
        self.workspace = ws
        self.ach = old_ach
        self.reset_activity()
        return act
