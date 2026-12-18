"""身体を動かす最初の回路：「脳幹と中脳の反射」（約 400 個の LIF）。

計画書 P3 の最初の一歩。学習はまだ入れず、生まれつき持っている反射だけを配線する。
上の階（P1 の考える回路・P2 の海馬）は、この反射の上に「やりたいこと」を足す形でつなぐ予定。

  ┌ 感覚 ───────────────┐      ┌ 回路 ───────────────────────────┐      ┌ 運動 ───┐
  │ 超音波×2 場所16＋近い16│ ───→ │ 危険 → 曲がる左/右（勝者総取り）, 下がる │ ───→ │ 左右の車輪 │
  │ 網膜    ON/OFF 1536    │ ───→ │ 上丘（8方向）→ 首を向ける              │ ───→ │ 首（SG90）  │
  │ 蝸牛    16帯×4         │ ───→ │ 驚き → 前進を止める（すくみ）          │      └──────────┘
  │ 固有感覚 首の角度 左/右 │ ───→ │ 首振りのリズム（CPG）, 前進            │
  │ バンパー 左/右の痛み    │ ───→ │ 下がる＋反対へ曲がる（引っこめ反射）    │
  └───────────────────────┘      └────────────────────────────────┘

それぞれの反射のもとにした脳のしくみ（どれも単純化した仮説）
  ・首振りのリズム：脊髄・脳幹の「中枢パターン発生器（CPG）」。2つの集団が抑え合い、
    疲れ（発火順応）で交代する（half-center 振動子）
  ・首の速さ→角度：眼球運動の「神経積分器」。首の命令は角度ではなく回す速さで出し、それを足し合わせる
  ・上丘：動くものの方向に目と首を向ける（定位反射）。自分が動くと景色が流れるので、
    ①網膜全体の動きで上丘全体を抑え、②首や体が回っている間は前庭感覚で上丘を抑える
    （サッカード抑制のまね。自分の動きで気をそらされないため）
  ・危険→回避：首が右を向いているときに近いなら左へ曲がる。固有感覚（首の角度）と危険の
    「両方がそろったときだけ」発火するニューロンで、どちらへ曲がるかを決める
  ・驚き：音の鳴り始めで前進を止める。ただし自分の車輪の音でも驚くので、
    前進の命令のコピー（随伴発射）で驚きを抑える
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuit import Circuit
from .encoders import CochleaEncoder, RetinaEncoder, SonarEncoder
from .motor import FS90R, SG90, ContinuousServo, MotorDecoder, PositionServo

N = 20  # 1つの運動集団のニューロン数


@dataclass
class Switches:
    """対照実験のためのスイッチ。False にするとその部分を切る。"""
    sonar: bool = True          # 超音波を使う
    scan: bool = True           # 首振りのリズム
    orient: bool = True         # 上丘の定位反射
    self_motion_cancel: bool = True  # 網膜全体の動きで上丘を抑える
    vestibular_gate: bool = True     # 首や体が回っている間は上丘を抑える（前庭感覚）
    startle: bool = True        # 音で驚いて止まる
    efference_copy: bool = True  # 前進の命令のコピーで自分の音への驚きを抑える
    wheels: bool = True         # 車輪を動かす（False なら首だけ）
    bumper: bool = True         # バンパー（ぶつかったときの痛み）
    body_sonar: bool = True     # 車体の前に固定した2個目の超音波


class Brainstem:
    PAN_LIMIT = 70.0      # 首を振ってよい範囲 [deg]
    PAN_SPEED = 80.0      # 首の集団が最大に発火したときの回る速さ [deg/s]

    def __init__(self, sw: Switches | None = None, seed: int = 0, sc_gain: float = 9.0,
                 extra_inputs: dict[str, int] | None = None, extend=None) -> None:
        """extra_inputs と extend は、上の階（body/mind.py）が入力と集団を足すための口。
        extend(circuit, self) は build() の直前に呼ばれる。"""
        self.sw = sw or Switches()
        self.rng = np.random.default_rng(seed)
        self.retina = RetinaEncoder(32, 24, rng=self.rng)
        self.sonar = SonarEncoder(danger_cm=40.0, rng=self.rng)        # 首の上
        self.sonar_body = SonarEncoder(danger_cm=40.0, rng=self.rng)   # 車体の前（固定）
        self.cochlea = CochleaEncoder(rng=self.rng)
        self.n_prop = 10
        self.n_bump = 10   # バンパー1つにつき 10 本の「痛み」の神経
        self.bump = (False, False)
        c = Circuit({"sonar": self.sonar.n, "sonar_body": self.sonar_body.n, "retina": self.retina.n,
                     "cochlea": self.cochlea.n, "proprio": 2 * self.n_prop,
                     "bumper": 2 * self.n_bump, **(extra_inputs or {})}, rng=self.rng)
        lif = dict(noise=1.0)
        # ---- 首振りのリズム（CPG） ----
        cpg = dict(noise=1.5, a_inc=0.3, tau_a=1500.0)
        c.add("CPG左", N, drive=22.0 if self.sw.scan else 0.0, **cpg)
        c.add("CPG右", N, drive=22.0 if self.sw.scan else 0.0, **cpg)
        c.connect("CPG左", "CPG右", -8.0)
        c.connect("CPG右", "CPG左", -8.0)
        c.connect("CPG左", "CPG左", 0.5)
        c.connect("CPG右", "CPG右", 0.5)
        # ---- 上丘（8方向 × 10個）。画像の左から右へ ----
        self.n_sc, self.sc_k = 8, 10
        c.add("上丘", self.n_sc * self.sc_k, tau_a=200.0, a_inc=0.5, **lif)
        w_sc = self._retina_to_sc(gain=sc_gain, cancel=1.3 if self.sw.self_motion_cancel else 0.0)
        if self.sw.orient:
            c.connect("retina", "上丘", w_sc)
        same = np.kron(np.eye(self.n_sc), np.ones((self.sc_k, self.sc_k)))
        c.connect("上丘", "上丘", same * 0.6 - (1 - same) * 0.3)  # 同じ方向は助け合い、他の方向は抑える
        # ---- 首を回す運動集団 ----
        c.add("首左", N, **lif)
        c.add("首右", N, **lif)
        c.connect("CPG左", "首左", 5.0)
        c.connect("CPG右", "首右", 5.0)
        ecc = (np.arange(self.n_sc) + 0.5) / self.n_sc * 2 - 1      # −1（左端）〜 +1（右端）
        w_l = np.repeat(np.clip(-ecc, 0, None), self.sc_k)[:, None] * np.ones((1, N)) * 2.0
        w_r = np.repeat(np.clip(ecc, 0, None), self.sc_k)[:, None] * np.ones((1, N)) * 2.0
        c.connect("上丘", "首左", w_l)
        c.connect("上丘", "首右", w_r)
        c.connect("上丘", "CPG左", -2.0)   # 何かに注目している間は首振りを止める
        c.connect("上丘", "CPG右", -2.0)
        c.connect("首左", "首右", -1.0)
        c.connect("首右", "首左", -1.0)
        # ---- 危険と回避 ----
        ns = self.sonar.n_place
        near = slice(ns, ns + self.sonar.n_near)
        very_near = slice(ns + 12, ns + self.sonar.n_near)
        c.add("危険", N, **lif)
        c.add("曲がる左", N, **lif)
        c.add("曲がる右", N, **lif)
        c.add("下がる", N, tau_a=1500.0, a_inc=0.4, **lif)
        c.add("前進", N, drive=16.5 if self.sw.wheels else 0.0, **lif)
        if self.sw.sonar:
            c.connect("sonar", "危険", 1.5, pre=near)
            c.connect("sonar", "下がる", 1.0, pre=very_near)
        if self.sw.body_sonar:
            c.connect("sonar_body", "危険", 1.5, pre=near)
            c.connect("sonar_body", "下がる", 1.0, pre=very_near)
        pl, pr = slice(0, self.n_prop), slice(self.n_prop, 2 * self.n_prop)
        # 危険だけでは少し足りず、首の角度の情報がそろうと発火する（同時入力の検出）
        c.connect("危険", "曲がる左", 3.0)
        c.connect("危険", "曲がる右", 3.0)
        c.connect("proprio", "曲がる右", 1.0, pre=pl)   # 首が左（＝障害物が左）→ 右へ
        c.connect("proprio", "曲がる左", 1.0, pre=pr)   # 首が右 → 左へ
        c.connect("曲がる左", "曲がる右", -3.0)
        c.connect("曲がる右", "曲がる左", -3.0)
        c.connect("曲がる左", "曲がる左", 0.8)          # 曲がり始めたら曲がり切る（ヒステリシス）
        c.connect("曲がる右", "曲がる右", 0.8)
        # ---- バンパー（痛み）→ 下がりながら反対へ曲がる ----
        bl, br = slice(0, self.n_bump), slice(self.n_bump, 2 * self.n_bump)
        if self.sw.bumper:
            c.connect("bumper", "下がる", 2.0)
            c.connect("bumper", "曲がる右", 2.5, pre=bl)   # 左がぶつかった → 右へ
            c.connect("bumper", "曲がる左", 2.5, pre=br)
        c.connect("下がる", "下がる", 0.9)                  # 一度下がり始めたら 0.5 秒ほど下がり続ける
        c.connect("危険", "前進", -3.0)
        c.connect("下がる", "前進", -3.0)
        c.connect("曲がる左", "前進", -1.5)
        c.connect("曲がる右", "前進", -1.5)
        # 危険なときは首振りを止めて、いま見ている方向の情報で曲がる
        c.connect("危険", "CPG左", -3.0)
        c.connect("危険", "CPG右", -3.0)
        # ---- 驚き（すくみ反射） ----
        c.add("驚き", 10, tau_a=800.0, a_inc=0.6, **lif)
        c.connect("驚き", "驚き", 1.0)   # 一度驚くと少しの間つづく（0.3〜0.5秒すくむ）
        if self.sw.startle:
            c.connect("cochlea", "驚き", 0.5)
            c.connect("驚き", "前進", -4.0)
        if self.sw.efference_copy:
            c.connect("前進", "驚き", -1.5)   # 自分で動いているときの音には驚かない
        if extend is not None:
            extend(c, self)
        c.build()
        self.c = c
        self.neck = MotorDecoder(N, max_rate_hz=80.0)
        self.wheel_l = MotorDecoder(N, max_rate_hz=120.0)
        self.wheel_r = MotorDecoder(N, max_rate_hz=120.0)
        self.pan_servo = PositionServo(SG90, limit_deg=self.PAN_LIMIT)
        self.left = ContinuousServo(FS90R)
        self.right = ContinuousServo(FS90R, reverse=True)  # 右の車輪は向きが逆に付く
        self.pan_target = 0.0
        self._last_pan = 0.0
        self.head_rate = 0.0
        self.gate_k = 0.1    # 回る速さ 1 deg/s あたりの上丘への抑制 [mV]
        self.sc_bias = 0.0   # 上の階から上丘への足し引き [mV]（怖いときに目をそらす、など）
        self.steer_bias = 0.0
        self.u_neck = 0.0
        self.u_l = self.u_r = 0.0
        self.p_prop = np.zeros(2 * self.n_prop, dtype=np.float32)

    def _retina_to_sc(self, gain: float, cancel: float) -> np.ndarray:
        w, h = self.retina.w, self.retina.h
        cols = np.tile(np.arange(w), h)                     # 画素ごとの列番号
        sector = (cols * self.n_sc) // w
        sector = np.concatenate([sector, sector])           # ON と OFF
        own = (sector[:, None] == np.repeat(np.arange(self.n_sc), self.sc_k)[None, :]).astype(np.float32)
        frac = 1.0 / self.n_sc
        return gain * (own - cancel * frac)                 # 全体が同じだけ動けば打ち消し合う

    # ---- センサーの新しい値（遅い） ----
    def see(self, frame: np.ndarray) -> None:
        self.retina.update(frame)

    def hear(self, samples: np.ndarray) -> None:
        self.cochlea.update(samples)

    def ping(self, distance_cm: float | None) -> None:
        self.sonar.update(distance_cm)

    def ping_body(self, distance_cm: float | None) -> None:
        self.sonar_body.update(distance_cm)

    def touch(self, left: bool, right: bool) -> None:
        self.bump = (bool(left), bool(right))

    # ---- 1ms 進める ----
    def step(self, dt_s: float = 0.001, extra_in: dict[str, np.ndarray] | None = None) -> np.ndarray:
        # 前庭感覚：首と体がどれだけの速さで回っているか [deg/s]。回っている間は景色が流れるので
        # 上丘を抑える（「目を動かしている間は見えにくい」サッカード抑制と同じ考え）
        pan_rate = (self.pan_servo.angle - self._last_pan) / dt_s
        self._last_pan = self.pan_servo.angle
        body_rate = np.rad2deg((self.right.speed - self.left.speed) * 0.41 / 0.10)
        self.head_rate = 0.9 * self.head_rate + 0.1 * abs(pan_rate + body_rate)
        if self.sw.vestibular_gate:
            self.c.extra_drive["上丘"] = -self.head_rate * self.gate_k + self.sc_bias
        elif self.sc_bias:
            self.c.extra_drive["上丘"] = self.sc_bias
        ang = self.pan_servo.angle / self.PAN_LIMIT
        self.p_prop[: self.n_prop] = np.clip(ang, 0, 1) * 0.15     # 首が左ほど「左」細胞が発火
        self.p_prop[self.n_prop:] = np.clip(-ang, 0, 1) * 0.15
        prop = self.rng.random(self.p_prop.size) < self.p_prop
        pb = np.repeat(np.array(self.bump, dtype=np.float32) * 0.2, self.n_bump)   # 押されている間 200Hz
        bump = self.rng.random(pb.size) < pb
        s = self.c.step({"sonar": self.sonar.step(), "sonar_body": self.sonar_body.step(), "retina": self.retina.step(),
                         "cochlea": self.cochlea.step(), "proprio": prop,
                         "bumper": bump, **(extra_in or {})})
        g = lambda name: self.c.get(name, s)  # noqa: E731
        self.u_neck = self.neck.step(g("首左"), g("首右"))
        # 神経積分器：首の命令（速さ）を足し合わせて目標角度にする
        self.pan_target = float(np.clip(self.pan_target + self.u_neck * self.PAN_SPEED * dt_s,
                                        -self.PAN_LIMIT, self.PAN_LIMIT))
        self.pan_servo.command(self.pan_target / self.PAN_LIMIT, dt_s)
        fwd, tl, tr, back = g("前進"), g("曲がる左"), g("曲がる右"), g("下がる")
        self.u_l = self.wheel_l.step(np.concatenate([fwd, tr]), np.concatenate([tl, back]))
        self.u_r = self.wheel_r.step(np.concatenate([fwd, tl]), np.concatenate([tr, back]))
        if self.steer_bias:   # 上の階からの「こっちへ行きたい」（左が正）。運動ニューロンで足し合わさる
            self.u_l = float(np.clip(self.u_l - self.steer_bias, -1, 1))
            self.u_r = float(np.clip(self.u_r + self.steer_bias, -1, 1))
        if not self.sw.wheels:
            self.u_l = self.u_r = 0.0
        self.left.command(self.u_l, dt_s)
        self.right.command(self.u_r, dt_s)
        return s

    def servo_pulses(self) -> dict[str, float]:
        """実機に送るパルス幅 [µs]。"""
        return {"pan": self.pan_servo.pulse_us(), "left": self.left.pulse_us(),
                "right": self.right.pulse_us()}

    def rates(self) -> dict[str, float]:
        """集団ごとの平均発火率（直近 1ms のスパイク数から。表示用）。"""
        return {k: float(self.c.get(k).mean() * 1000) for k in self.c.pops}
