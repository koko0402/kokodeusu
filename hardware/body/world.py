"""実機がなくても試せる「仮想の部屋と仮想のロボット」。

部品リストのロボットと同じ寸法・同じセンサーのくせを持たせてある（数値は README の表）。
  ・2輪（FS90R）＋首振り（SG90）。首の上にカメラと超音波センサー
  ・超音波：首の上に1個＋車体の前に固定で1個。見える範囲 約15°、2〜400cm、測れないことがある、少し誤差がある
  ・カメラ：横の視野 66°（Camera Module 3）、64×48 の白黒で描く、ノイズあり
  ・バンパー：前の左右にマイクロスイッチ（超音波は首の向きしか見えないので、横からぶつかったとき用）
  ・マイク：16kHz。人の声（の代わりの音）と、車輪サーボの「ウィーン」という自分の音
  ・部屋：3m 四方の壁と箱。部屋の中を「人」が歩き回り、ときどき声を出す

座標は m、角度はラジアン（左回りが正）。描画は numpy だけで行う（光線を飛ばす方式）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ロボットの寸法（README の部品表と合わせる）
WHEEL_BASE = 0.10        # 左右の車輪の間隔 [m]
WHEEL_DIAM = 0.06        # 車輪の直径 [m]（FS90R 用ホイールを想定）
FS90R_RPM = 130.0        # FS90R の最高回転数（秋月の仕様）
V_MAX = FS90R_RPM / 60.0 * np.pi * WHEEL_DIAM  # 約 0.41 m/s
ROBOT_R = 0.08           # ロボットの半径 [m]（ぶつかり判定に使う）
CAM_FOV = np.deg2rad(66.0)
SONAR_CONE = np.deg2rad(15.0)


@dataclass
class Person:
    x: float
    y: float
    r: float = 0.15
    speed: float = 0.3
    target: tuple[float, float] = (1.5, 1.5)
    talking: bool = False
    talk_left: float = 0.0
    f0: float = 180.0


@dataclass
class RobotState:
    x: float = 0.5
    y: float = 0.5
    th: float = 0.0          # 体の向き
    pan: float = 0.0         # 首の角度（体に対して、左が正）
    vl: float = 0.0          # 左車輪の速さ −1〜1
    vr: float = 0.0
    touching: bool = False   # いま何かに触れているか
    collisions: int = 0      # ぶつかった回数（触れ始めた回数）
    path: list = field(default_factory=list)


class World:
    def __init__(self, seed: int = 0, size: float = 3.0, n_boxes: int = 5,
                 with_person: bool = True, cam_w: int = 64, cam_h: int = 48) -> None:
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.cam_w, self.cam_h = cam_w, cam_h
        s = size
        segs = [(0, 0, s, 0), (s, 0, s, s), (s, s, 0, s), (0, s, 0, 0)]
        shade = [150, 135, 150, 135]           # 壁の明るさ（0〜255）
        self.boxes = []
        tries = 0
        while len(self.boxes) < n_boxes and tries < 500:
            tries += 1
            w, h = self.rng.uniform(0.2, 0.5, 2)
            x0, y0 = self.rng.uniform(0.3, s - 0.3 - w), self.rng.uniform(0.3, s - 0.3 - h)
            if x0 < 0.9 and y0 < 0.9:          # スタート地点はあけておく
                continue
            if any(not (x0 > b[2] + 0.25 or x0 + w < b[0] - 0.25 or y0 > b[3] + 0.25 or y0 + h < b[1] - 0.25)
                   for b in self.boxes):
                continue
            self.boxes.append((x0, y0, x0 + w, y0 + h))
            c = float(self.rng.uniform(50, 100))
            segs += [(x0, y0, x0 + w, y0), (x0 + w, y0, x0 + w, y0 + h),
                     (x0 + w, y0 + h, x0, y0 + h), (x0, y0 + h, x0, y0)]
            shade += [c, c * 0.85, c, c * 0.85]
        self.segs = np.array(segs, dtype=np.float64)
        self.shade = np.array(shade, dtype=np.float64)
        self.robot = RobotState()
        self.person = None
        if with_person:
            p = self._free_point(away_from=(self.robot.x, self.robot.y))
            self.person = Person(x=p[0], y=p[1], target=self._free_point(),
                                 f0=float(self.rng.uniform(150, 250)))
        self.t = 0.0
        self.audio_phase = 0.0

    # ---------- 部屋の形 ----------
    def _inside_box(self, x: float, y: float, margin: float) -> bool:
        return any(b[0] - margin < x < b[2] + margin and b[1] - margin < y < b[3] + margin
                   for b in self.boxes)

    def _free_point(self, away_from: tuple[float, float] | None = None) -> tuple[float, float]:
        for _ in range(1000):
            x, y = self.rng.uniform(0.3, self.size - 0.3, 2)
            if self._inside_box(x, y, 0.25):
                continue
            if away_from is not None and np.hypot(x - away_from[0], y - away_from[1]) < 0.6:
                continue
            return float(x), float(y)
        return self.size / 2, self.size / 2

    def _ray(self, ox: float, oy: float, ang: np.ndarray, with_person: bool = True):
        """光線を飛ばして、最初に当たった距離と明るさを返す（全部まとめて計算）。"""
        dx, dy = np.cos(ang), np.sin(ang)
        x1, y1, x2, y2 = self.segs.T
        ex, ey = x2 - x1, y2 - y1
        den = dx[:, None] * ey[None, :] - dy[:, None] * ex[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - ox)[None, :] * ey[None, :] - (y1 - oy)[None, :] * ex[None, :]) / den
            u = ((x1 - ox)[None, :] * dy[:, None] - (y1 - oy)[None, :] * dx[:, None]) / den
        ok = (np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
        t = np.where(ok, t, np.inf)
        k = np.argmin(t, axis=1)
        dist = t[np.arange(ang.size), k]
        bright = self.shade[k].copy()
        if with_person and self.person is not None:
            p = self.person
            fx, fy = ox - p.x, oy - p.y
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - p.r * p.r
            disc = b * b - c
            tp = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
            tp = np.where(tp > 1e-6, tp, np.inf)
            hit = tp < dist
            dist = np.where(hit, tp, dist)
            bright = np.where(hit, 235.0, bright)
        return dist, bright

    # ---------- センサー ----------
    def head_angle(self) -> float:
        return self.robot.th + self.robot.pan

    def sonar(self, on_head: bool = True) -> float | None:
        """HC-SR04 のまね。見える範囲の中で一番近いもの [cm]。測れないときは None。

        on_head=True は首の上（首と一緒に回る）、False は車体の前に固定したもの。
        """
        r = self.robot
        center = self.head_angle() if on_head else r.th
        ang = center + np.linspace(-SONAR_CONE / 2, SONAR_CONE / 2, 7)
        hx, hy = r.x + 0.04 * np.cos(r.th), r.y + 0.04 * np.sin(r.th)
        d, _ = self._ray(hx, hy, ang)
        d = float(np.min(d)) * 100.0
        if d > 400 or self.rng.random() < 0.03:   # 遠すぎる・反射が返ってこない
            return None
        return max(2.0, d + float(self.rng.normal(0, 0.5 + 0.01 * d)))

    def camera(self) -> np.ndarray:
        """首の向きに 64×48 の白黒画像を描く（uint8）。"""
        r = self.robot
        w, h = self.cam_w, self.cam_h
        rel = np.linspace(CAM_FOV / 2, -CAM_FOV / 2, w)   # 左から右へ
        ang = self.head_angle() + rel
        hx, hy = r.x + 0.04 * np.cos(r.th), r.y + 0.04 * np.sin(r.th)
        d, br = self._ray(hx, hy, ang)
        d = d * np.cos(rel)                                 # 魚眼にならないよう補正
        f = (h / 2) / np.tan(np.deg2rad(41.0) / 2)          # 縦の視野 41°
        wall_h = 0.30                                       # 壁・箱の高さ（カメラより上の分）
        top = np.clip(h / 2 - f * wall_h / np.maximum(d, 1e-3), 0, h)
        bot = np.clip(h / 2 + f * 0.08 / np.maximum(d, 1e-3), 0, h)  # カメラの高さ 8cm
        rows = np.arange(h)[:, None]
        img = np.where(rows < h / 2, 175.0, 60.0) * np.ones((1, w))   # 天井と床
        obj = (rows >= top[None, :]) & (rows < bot[None, :])
        lit = br / (1.0 + 0.15 * d)                          # 遠いほど少し暗い
        img = np.where(obj, lit[None, :], img)
        img += self.rng.normal(0, 2.0, img.shape)            # カメラのノイズ
        return np.clip(img, 0, 255).astype(np.uint8)

    def microphone(self, n: int = 256, fs: int = 16000) -> np.ndarray:
        """16ms ぶんの音。人の声（倍音のある音）＋車輪の音＋背景のざわざわ。"""
        t = (np.arange(n) + self.audio_phase) / fs
        self.audio_phase += n
        x = self.rng.normal(0, 0.002, n)
        p = self.person
        if p is not None and p.talking:
            d = np.hypot(p.x - self.robot.x, p.y - self.robot.y)
            amp = 0.05 / (d + 0.3)
            for k, a in ((1, 1.0), (2, 0.6), (3, 0.4), (5, 0.25), (8, 0.15)):
                x += amp * a * np.sin(2 * np.pi * p.f0 * k * t)
        whine = (abs(self.robot.vl) + abs(self.robot.vr)) / 2
        if whine > 0.02:   # サーボのモーター音（2.8kHz 付近）。自分の出す音も耳に入る
            x += 0.01 * whine * np.sin(2 * np.pi * 2800 * t) + self.rng.normal(0, 0.003 * whine, n)
        return x.astype(np.float32)

    # ---------- 動き ----------
    def _hits(self, x: float, y: float) -> bool:
        s = self.size
        if x < ROBOT_R or y < ROBOT_R or x > s - ROBOT_R or y > s - ROBOT_R:
            return True
        if self._inside_box(x, y, ROBOT_R):
            return True
        p = self.person
        return p is not None and np.hypot(p.x - x, p.y - y) < p.r + ROBOT_R

    def _solid(self, x: float, y: float) -> bool:
        s = self.size
        if x <= 0 or y <= 0 or x >= s or y >= s or self._inside_box(x, y, 0.0):
            return True
        p = self.person
        return p is not None and np.hypot(p.x - x, p.y - y) < p.r

    def bumpers(self) -> tuple[bool, bool]:
        """前の左右に付けたマイクロスイッチ（バンパー）。何かに押されていれば True。"""
        r = self.robot
        out = []
        for side in (+0.6, -0.6):   # 左前・右前（中心から ±34°）
            ok = False
            for a in (side * 0.4, side, side * 1.6, side * 2.2):   # 左右それぞれ 14°〜76° を見張る
                px = r.x + (ROBOT_R + 0.012) * np.cos(r.th + a)
                py = r.y + (ROBOT_R + 0.012) * np.sin(r.th + a)
                ok |= self._solid(px, py)
            out.append(bool(ok))
        return out[0], out[1]

    def set_servos(self, pan_deg: float, left_speed: float, right_speed: float) -> None:
        self.robot.pan = float(np.deg2rad(pan_deg))
        self.robot.vl, self.robot.vr = float(left_speed), float(right_speed)

    def step(self, dt: float) -> None:
        r = self.robot
        vl, vr = r.vl * V_MAX, r.vr * V_MAX
        v = (vl + vr) / 2
        w = (vr - vl) / WHEEL_BASE
        nth = r.th + w * dt
        nx = r.x + v * np.cos(nth) * dt
        ny = r.y + v * np.sin(nth) * dt
        if self._hits(nx, ny):
            if not r.touching:
                r.collisions += 1
            r.touching = True
            r.th = nth                 # その場で向きは変えられる
            # 壁にこすれながら滑る（x だけ・y だけ動けるなら動く。本物の車輪も少し滑る）
            if not self._hits(nx, r.y):
                r.x = r.x + 0.5 * (nx - r.x)
            elif not self._hits(r.x, ny):
                r.y = r.y + 0.5 * (ny - r.y)
        else:
            r.touching = False
            r.x, r.y, r.th = nx, ny, nth
        r.path.append((r.x, r.y))
        p = self.person
        if p is not None:
            dx, dy = p.target[0] - p.x, p.target[1] - p.y
            d = np.hypot(dx, dy)
            if d < 0.05:
                p.target = self._free_point()
            else:
                nx, ny = p.x + p.speed * dt * dx / d, p.y + p.speed * dt * dy / d
                d_now = np.hypot(p.x - r.x, p.y - r.y)
                d_new = np.hypot(nx - r.x, ny - r.y)
                if not self._inside_box(nx, ny, p.r) and (d_new > p.r + ROBOT_R or d_new > d_now):
                    p.x, p.y = nx, ny
                else:
                    p.target = self._free_point()
            p.talk_left -= dt
            if p.talk_left <= 0:
                p.talking = not p.talking
                p.talk_left = float(self.rng.uniform(0.4, 1.5) if p.talking else self.rng.uniform(1.0, 4.0))
        self.t += dt

    def person_bearing(self) -> float | None:
        """首の向きから見た人の方向（左が正、ラジアン）。いなければ None。"""
        if self.person is None:
            return None
        r = self.robot
        a = np.arctan2(self.person.y - r.y, self.person.x - r.x) - self.head_angle()
        return float((a + np.pi) % (2 * np.pi) - np.pi)
