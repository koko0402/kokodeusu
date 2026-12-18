"""運動ニューロンの発火を、サーボへの命令（パルス幅）に変える。

脊髄の運動ニューロンと同じく「押す側（主動筋）」と「引く側（拮抗筋）」の
2つの集団を1つの関節に割り当てる。

    指令 = (押す側の発火率 − 引く側の発火率) / 最大発火率     … −1〜+1

発火率は「スパイクが来るたびに少し上がって、ゆっくり下がる」量（指数フィルタ）で測る。
これは筋肉がスパイクを足し合わせて力にするのと同じ（筋肉のローパス特性）。

サーボの種類は2つ。
  ・PositionServo   … SG90 など角度サーボ。指令は「目標角度」（首振りに使う）
  ・ContinuousServo … FS90R など連続回転サーボ。指令は「回る速さ」（車輪に使う）

どちらにも安全装置をつける。
  ・角度の上限・下限、1秒あたりに動ける角度の上限（急に動いて壊れないように）
  ・見張り番（watchdog）：脳から一定時間命令が来なければ車輪を止める
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RateDecoder:
    """スパイクの列から発火率 [Hz] を推定する（集団の平均）。"""

    def __init__(self, n: int, tau_ms: float = 50.0, dt: float = 1.0) -> None:
        self.n = n
        self.decay = float(np.exp(-dt / tau_ms))
        self.k = 1000.0 / tau_ms  # スパイク1発で何 Hz ぶん上がるか
        self.rate = 0.0

    def step(self, spikes: np.ndarray) -> float:
        self.rate = self.rate * self.decay + self.k * float(np.count_nonzero(spikes)) / self.n
        return self.rate


@dataclass
class ServoSpec:
    """サーボ1台の仕様。パルス幅はデータシートの値（個体差があるので実機で調整する）。"""
    name: str
    min_us: float = 500.0       # 一番端のパルス幅 [µs]
    max_us: float = 2400.0      # 反対の端のパルス幅 [µs]
    center_us: float = 1500.0   # 真ん中（連続回転サーボでは「止まる」パルス幅）
    min_deg: float = -90.0
    max_deg: float = 90.0
    max_deg_per_s: float = 300.0  # 1秒あたりに動いてよい角度（SG90 は 0.1秒/60°＝600°/秒が限界）


class PositionServo:
    """角度サーボ（SG90）。指令 −1〜+1 を角度にして、ゆっくり目標に近づける。"""

    def __init__(self, spec: ServoSpec, limit_deg: float | None = None) -> None:
        self.spec = spec
        self.limit = limit_deg if limit_deg is not None else min(-spec.min_deg, spec.max_deg)
        self.angle = 0.0

    def command(self, u: float, dt_s: float) -> float:
        """u は −1〜+1。目標角度 = u × limit。戻り値は今の角度 [deg]。"""
        target = float(np.clip(u, -1, 1)) * self.limit
        step = self.spec.max_deg_per_s * dt_s
        self.angle += float(np.clip(target - self.angle, -step, step))
        return self.angle

    def pulse_us(self) -> float:
        s = self.spec
        frac = (self.angle - s.min_deg) / (s.max_deg - s.min_deg)
        return float(np.clip(s.min_us + frac * (s.max_us - s.min_us), s.min_us, s.max_us))


class ContinuousServo:
    """連続回転サーボ（FS90R）。指令 −1〜+1 を回転の速さにする。

    1500µs 付近で止まり、そこから ±span_us で最大速度（FS90R は約 130rpm）。
    止まる位置は個体ごとにずれるので、実機では trim_us を調整する。
    """

    def __init__(self, spec: ServoSpec, span_us: float = 400.0, trim_us: float = 0.0,
                 reverse: bool = False, deadband: float = 0.05,
                 max_accel_per_s: float = 4.0) -> None:
        self.spec = spec
        self.span = span_us
        self.trim = trim_us
        self.sign = -1.0 if reverse else 1.0
        self.deadband = deadband
        self.max_accel = max_accel_per_s
        self.speed = 0.0  # −1〜+1

    def command(self, u: float, dt_s: float) -> float:
        u = float(np.clip(u, -1, 1))
        if abs(u) < self.deadband:
            u = 0.0
        step = self.max_accel * dt_s
        self.speed += float(np.clip(u - self.speed, -step, step))
        return self.speed

    def stop(self) -> None:
        self.speed = 0.0

    def pulse_us(self) -> float:
        if self.speed == 0.0:
            return self.spec.center_us + self.trim
        return float(self.spec.center_us + self.trim + self.sign * self.speed * self.span)


class MotorDecoder:
    """運動ニューロン集団（押す側・引く側）→ 指令 −1〜+1。

    max_rate_hz の発火率の差で指令が ±1 になる。
    """

    def __init__(self, n_per_side: int, max_rate_hz: float = 100.0, tau_ms: float = 50.0,
                 dt: float = 1.0) -> None:
        self.pos = RateDecoder(n_per_side, tau_ms, dt)
        self.neg = RateDecoder(n_per_side, tau_ms, dt)
        self.max_rate = max_rate_hz

    def step(self, spikes_pos: np.ndarray, spikes_neg: np.ndarray) -> float:
        rp = self.pos.step(spikes_pos)
        rn = self.neg.step(spikes_neg)
        return float(np.clip((rp - rn) / self.max_rate, -1.0, 1.0))


class Watchdog:
    """脳からの命令が timeout_s より長く途切れたら True を返す（車輪を止める合図）。"""

    def __init__(self, timeout_s: float = 0.5) -> None:
        self.timeout = timeout_s
        self.last = None

    def feed(self, t_s: float) -> None:
        self.last = t_s

    def expired(self, t_s: float) -> bool:
        return self.last is None or (t_s - self.last) > self.timeout


# このロボットで使うサーボ（配線図・README の表と合わせる）
SG90 = ServoSpec("SG90", min_us=500, max_us=2400, center_us=1450, min_deg=-90, max_deg=90)
FS90R = ServoSpec("FS90R", min_us=700, max_us=2300, center_us=1500)
