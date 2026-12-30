"""LIF（Leaky Integrate-and-Fire）ニューロンの集団。

すべてのモジュールがこの1つの部品を使う。ニューロン1個の式は次のとおり。

    tau_m * dv/dt = -v + i - a - 抑制
    tau_s * di/dt = -i            （スパイクが届くと i がはね上がる）
    tau_a * da/dt = -a            （自分が発火すると a が増える＝疲れ、発火順応）
    a2 は同じしくみで数十秒かけて抜ける「飽き」（ゆっくりした後過分極）

v は静止電位を0とした膜電位 [mV]。v がしきい値 v_th を超えたら発火し、
0 に戻って不応期 t_ref の間は止まる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LIFParams:
    tau_m: float = 10.0      # 膜の時定数 [ms]
    tau_s: float = 5.0       # シナプス電流の時定数 [ms]
    v_th: float = 15.0       # しきい値 [mV]
    t_ref: float = 2.0       # 不応期 [ms]
    tau_a: float = 400.0     # 疲れ（発火順応）が抜ける時定数 [ms]
    a_inc: float = 0.0       # 1回発火するごとにたまる疲れ [mV]
    noise: float = 0.0       # 自発的なゆらぎの強さ [mV/√ms]
    tau_a2: float = 30000.0  # ゆっくりした疲れ（飽き）が抜ける時定数 [ms]
    a2_inc: float = 0.0      # 1回発火するごとにたまる飽き [mV]


class LIF:
    def __init__(self, n: int, p: LIFParams | None = None, dt: float = 1.0,
                 rng: np.random.Generator | None = None) -> None:
        self.n = n
        self.p = p or LIFParams()
        self.dt = dt
        self.rng = rng or np.random.default_rng()
        self.v = np.zeros(n, dtype=np.float32)
        self.i = np.zeros(n, dtype=np.float32)
        self.a = np.zeros(n, dtype=np.float32)
        self.a2 = np.zeros(n, dtype=np.float32)   # 数十秒かけて抜ける「飽き」
        self.ref = np.zeros(n, dtype=np.float32)
        self.spikes = np.zeros(n, dtype=bool)
        self.a2_scale: np.ndarray | None = None   # ニューロンごとの飽きのたまりやすさ（None なら全部 1）
        self._ds = np.float32(np.exp(-dt / self.p.tau_s))
        self._da = np.float32(np.exp(-dt / self.p.tau_a))
        self._da2 = np.float32(np.exp(-dt / self.p.tau_a2))

    def reset(self) -> None:
        for x in (self.v, self.i, self.a, self.a2, self.ref):
            x[:] = 0
        self.spikes[:] = False

    def receive(self, current: np.ndarray | float) -> None:
        """シナプスから届いた電流を足す（スパイク1発ぶんのはね上がり）。"""
        self.i += current

    def step(self, drive: np.ndarray | float = 0.0, inhibition: float = 0.0,
             noise_scale: float = 1.0) -> np.ndarray:
        p, dt = self.p, self.dt
        dv = (-self.v + self.i + drive - self.a - self.a2 - inhibition) * (dt / p.tau_m)
        if p.noise > 0 and noise_scale > 0:
            dv = dv + self.rng.standard_normal(self.n).astype(np.float32) * (p.noise * noise_scale * np.sqrt(dt))
        ok = self.ref <= 0
        self.v = np.where(ok, self.v + dv, self.v)
        s = ok & (self.v >= p.v_th)
        self.v[s] = 0.0
        self.ref[s] = p.t_ref
        self.ref -= dt
        self.a *= self._da
        if p.a_inc:
            self.a[s] += p.a_inc
        if self.a2_scale is not None or p.a2_inc:
            self.a2 *= self._da2
            if self.a2_scale is not None:
                # ニューロンごとに飽きのたまり方を変える（欲求があるものには飽きにくい）
                self.a2[s] += p.a2_inc * self.a2_scale[s]
            else:
                self.a2[s] += p.a2_inc
        self.i *= self._ds
        self.spikes = s
        return s
