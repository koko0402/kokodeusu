"""感じる → 決める → 歩く：人工脳の発火で体を動かす回路（2026-12-22、仮説H17）。

  欲求      空腹・疲れ・さみしさ・退屈。強いほど速く発火する（各20個）
    ↓ 学習する結合（はじめは全部同じ強さ＝何をすれば楽になるか知らない）
  行動      食卓・寝床・友だち・猫・本棚。互いに抑え合い、1つだけが燃え続ける（各20個）
    ↓ においの向きの細胞と「両方来たときだけ」発火する中継細胞
  運動      左へ曲がる・右へ曲がる・前へ（各20個）
    ↓
  足のリズム 左足と右足の半中枢。抑え合いと疲れで交互に発火し、切り替わるたびに1歩進む（各20個）

体が動くのは足のリズムが切り替わったときだけ。どこへ行くかを決めるプログラムはない。

生まれつきの配線（作り込み）：行動 → 中継 → 運動 → 足。「食卓へ行く」と決まれば食卓のにおいをたどれる。
学ぶところ：欲求 → 行動。空腹のとき食卓を選ぶ理由は、はじめはどこにもない。

学習則は3要素則（報酬つきヘッブ則）。前と後が一緒に発火した跡（適格性の跡）に、
ドーパミンのつもりの信号 δ = 欲求が減った速さ − そのふだんの値 をかけて結合を変える。
δ が出るのは、行き着いて何かをしている間だけ。
報酬を「欲求が目標からのずれをどれだけ減らしたか」とするのは
Keramati & Gutkin (2014, eLife) の恒常性の強化学習の考え方による。

計算は M 体ぶんをまとめて行う（配列の先頭の軸が個体）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.core.garden import FAR, PLACES, Garden
from brain.engine.lif import LIF, LIFParams

NEEDS = ["空腹", "疲れ", "さみしさ", "退屈"]
EAT, SLEEP, FRIEND, CAT, BOOK = range(5)
A = len(PLACES)
Q = len(NEEDS)
N = 20          # 1集団のニューロン数
NG = 10         # 中継細胞（行動 × 左・右・到着）の数


@dataclass
class DriveConfig:
    learn: bool = True
    shuffle: bool = False       # ドーパミンを、別の箱の同じ番号の個体のものと入れ替える
    lr: float = 0.0016
    w0: float = 0.45            # 欲求→行動の初めの強さ（1シナプス、mV）
    w_max: float = 1.6
    tau_e: float = 2000.0       # 適格性の跡 [ms]
    tau_rbar: float = 60000.0   # ふだんの報酬
    slow_noise: float = 1.8     # 行動の集団にかかるゆっくりしたゆらぎ [mV]
    # 欲求がたまる時定数の秒数と、満たされる秒数
    rise: tuple = (200.0, 300.0, 180.0, 190.0)
    walk_tired: float = 420.0   # 歩き続けたときに、疲れが0から1までたまる秒数
    relief: tuple = (9.0, 16.0, 9.0, 11.0)
    joy: float = 6.0            # 心地よさが、いましている行動を後押しする電流の最大 [mV]
    stride: float = 0.56        # 1歩の長さ [m]
    turn: float = 3.2           # 曲がる速さの最大 [rad/s]


class NoisePool:
    """先に作っておいた正規乱数を、毎回ばらばらの位置から切り出す（1msごとに作り直すより速い）。"""

    def __init__(self, rng: np.random.Generator, size: int = 1 << 21) -> None:
        self.rng, self.size = rng, size
        self.pool = rng.standard_normal(size, dtype=np.float32)

    def standard_normal(self, n: int) -> np.ndarray:
        o = int(self.rng.integers(0, self.size - n))
        return self.pool[o:o + n]


class BodyBrains:
    """boxes 個の箱庭 × 4体。箱どうしは互いに見えない。"""

    def __init__(self, garden: Garden, boxes: int = 1, seed: int = 0, cfg: DriveConfig | None = None) -> None:
        self.g, self.boxes, self.cfg = garden, boxes, cfg or DriveConfig()
        M = self.M = boxes * 4
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.who = np.tile(np.arange(4), boxes)
        pool = NoisePool(r)
        lif = lambda n, **k: LIF(M * n, LIFParams(**k), rng=pool)  # noqa: E731
        self.need = lif(Q * N, noise=1.2)
        self.act = lif(A * N, noise=1.2, a2_inc=0.003, tau_a2=30000.0)
        self.gate = lif(A * 3 * NG, noise=0.8)              # 左・右・到着
        self.motor = lif(3 * N, noise=0.8)                  # 左・右・前
        self.cpg = lif(2 * N, noise=0.6, a_inc=0.55, tau_a=350.0)
        # 欲求 → 行動。個体差は、初めのわずかなばらつきと、その後の経験だけ
        self.w = (self.cfg.w0 * r.uniform(0.9, 1.1, (M, Q * N, A * N))).astype(np.float32)
        self.elig = np.zeros_like(self.w)
        self.joy = np.zeros((M, A), np.float32)
        self.nmda = np.zeros((M, A), np.float32)
        self.xt = np.zeros((M, Q * N), np.float32)
        self.yt = np.zeros((M, A * N), np.float32)
        self.slow = np.zeros((M, A), np.float32)
        # 体
        self.level = r.uniform(0.25, 0.6, (M, Q)).astype(np.float32)
        start = garden.free_xz[r.integers(0, len(garden.free_xz), M)]
        self.x, self.z = start[:, 0].astype(np.float32), start[:, 1].astype(np.float32)
        self.yaw = r.uniform(-np.pi, np.pi, M).astype(np.float32)
        self.speed = np.zeros(M, np.float32)
        self.foot = np.zeros(M, int)            # いま着いている足
        self.last_step = np.full(M, 9999.0)
        self.steps = np.zeros(M)                # 数えた歩数（足のリズムの位相）
        self.step_ms = np.full(M, 500.0)
        self.rbar = np.zeros(M, np.float32)
        self.dop = np.zeros(M, np.float32)
        self.thought = 0.0                      # 考えから行動の集団への電流（experiments で使う）
        self.t = 0
        z = lambda *s: np.zeros((M, *s), np.float32)  # noqa: E731
        self.r_need, self.r_act, self.r_mot, self.r_cpg, self.r_arr = z(Q), z(A), z(3), z(2), z(A)   # なめらかにした発火率 [Hz]
        self.dist, self.ang = z(A) + FAR, z(A)
        self.wall = z(2)
        self.doing = np.full(M, -1)
        self.cnt = {k: np.zeros((M, n), np.float32) for k, n in (("need", Q), ("act", A), ("mot", 3), ("cpg", 2))}
        self.cnt["gate"] = np.zeros((M, A, 3), np.float32)
        self.blocked = 0

    # ---- 感覚（20msごと） ----
    def sense(self) -> None:
        g, M = self.g, self.M
        for k in range(A):
            if k == FRIEND:
                continue
            self.dist[:, k], self.ang[:, k] = g.smell(g.spot_cell[k, self.who], self.x, self.z, self.yaw)
        # 友だち：同じ箱のいちばん近い相手のにおいをたどる
        cell = g.cell_of(self.x, self.z)
        ok = g.free.ravel()[cell]
        best, ang = np.full(M, FAR, np.float32), np.zeros(M, np.float32)
        base = np.arange(M) // 4 * 4
        for s in range(1, 4):
            o = base + (self.who + s) % 4
            d, a = g.smell(cell[o], self.x, self.z, self.yaw)
            eu = np.hypot(self.x[o] - self.x, self.z[o] - self.z)
            near = eu < 1.0
            a2 = np.arctan2(self.x[o] - self.x, self.z[o] - self.z) - self.yaw
            d, a = np.where(near, eu, np.where(ok[o], d, FAR)), np.where(near, np.arctan2(np.sin(a2), np.cos(a2)), a)
            m = d < best
            best[m], ang[m] = d[m], a[m]
        self.dist[:, FRIEND], self.ang[:, FRIEND] = best, ang
        # ひげ：左前・右前 0.55m に壁か人があるか
        for i, da in enumerate((0.6, -0.6)):
            px, pz = self.x + 0.55 * np.sin(self.yaw + da), self.z + 0.55 * np.cos(self.yaw + da)
            hit = ~g.is_free(px, pz)
            for s in range(1, 4):
                o = base + (self.who + s) % 4
                hit |= np.hypot(self.x[o] - px, self.z[o] - pz) < 0.45
            self.wall[:, i] = hit
        reach = np.full(A, 0.45, np.float32)
        reach[FRIEND] = 1.3
        self.here = self.dist < reach
        a = self.ang
        self.side = np.stack([np.clip(a / 0.5, 0, 1), np.clip(-a / 0.5, 0, 1)], axis=2)
        self.level_drive = 9.0 + 13.0 * self.level

    # ---- 1ms ----
    def step(self) -> None:
        c, M = self.cfg, self.M
        if self.t % 20 == 0:
            self.sense()
            self.slow += -self.slow * 0.02 / 6.0 + self.rng.standard_normal((M, A)).astype(np.float32) * c.slow_noise * np.sqrt(2 * 0.02 / 6.0)
        cn = self.cnt
        # 欲求
        # 欲求どうしも抑え合うので、いちばん強い欲求が目立つ
        q = cn["need"]
        self.need.receive(np.repeat(-1.2 * (q.sum(1, keepdims=True) - q), N, axis=1).ravel())
        s_need = self.need.step(np.repeat(self.level_drive, N, axis=1).ravel()).reshape(M, -1)
        # 行動：欲求からの入力 ＋ 自分を支える（nmda）− ほかの行動からの抑制
        if cn["need"].any():
            inp = np.matmul(self._pre[:, None, :], self.w)[:, 0]
        else:
            inp = np.zeros((M, A * N), np.float32)
        ca = cn["act"]
        self.act.receive(inp.ravel())
        # NMDA のようにゆっくり抜けて頭打ちになる電流（時定数0.1秒）。一度決めたことがしばらく続く
        # （Wang 2002 の意思決定回路と同じ考え）。疲れ a2 がたまると、ほかの行動に席をゆずる
        # joy：いま楽になっている行動は、その心地よさがあるうちは続く（食べ始めると食欲が続くのと同じ）
        g = self.nmda / (self.nmda + 30.0)
        d = 9.0 + self.slow + self.thought + c.joy * self.joy + 12.0 * g - 15.0 * (g.sum(1, keepdims=True) - g)
        s_act = self.act.step(np.repeat(d, N, axis=1).ravel().astype(np.float32)).reshape(M, -1)
        # 中継：行動 と においの向き（または到着）が重なったときだけ発火
        # 合う感覚がないあいだは強く抑えられている（行動だけでは発火しない）
        sens = np.concatenate([-9.0 + 17.0 * self.side, np.where(self.here, 8.0, -20.0)[:, :, None]], axis=2)
        self.gate.receive(np.repeat((1.6 * ca)[:, :, None], 3 * NG, axis=2).ravel())
        s_gate = self.gate.step(np.repeat(sens, NG, axis=2).ravel().astype(np.float32)).reshape(M, A, 3, NG)
        # 運動：中継とひげ → 左・右・前
        cg, cm = cn["gate"], cn["mot"]
        lr = cg.sum(1)
        mi = np.stack([3.4 * lr[:, 0] - 2.0 * cm[:, 1], 3.4 * lr[:, 1] - 2.0 * cm[:, 0],
                       2.0 * ca.sum(1) - 7.0 * lr[:, 2]], axis=1)
        self.motor.receive(np.repeat(mi, N, axis=1).ravel())
        md = np.stack([4.0 + 11.0 * self.wall[:, 1], 4.0 + 11.0 * self.wall[:, 0], np.full(M, 3.0)], axis=1)
        s_mot = self.motor.step(np.repeat(md, N, axis=1).ravel().astype(np.float32)).reshape(M, 3, N)
        # 足：前へ が両足を後押しし、左右は抑え合う
        cc = cn["cpg"]
        self.cpg.receive(np.repeat(2.6 * cm[:, 2:3] - 4.0 * cc[:, ::-1] + 0.3 * cc, N, axis=1).ravel())
        s_cpg = self.cpg.step(5.0).reshape(M, 2, N)

        self._pre = s_need.astype(np.float32)
        cn["need"] = self._pre.reshape(M, Q, N).sum(2)
        cn["act"] = s_act.reshape(M, A, N).sum(2).astype(np.float32)
        cn["gate"] = s_gate.sum(3).astype(np.float32)
        cn["mot"] = s_mot.sum(2).astype(np.float32)
        cn["cpg"] = s_cpg.sum(2).astype(np.float32)
        k = 1 / 60.0
        self.nmda += (cn["act"] * 1000 / N - self.nmda) * 0.01
        self.r_need += (cn["need"] * 1000 / N - self.r_need) * k
        self.r_act += (cn["act"] * 1000 / N - self.r_act) * k
        self.r_mot += (cn["mot"] * 1000 / N - self.r_mot) * k
        self.r_cpg += (cn["cpg"] * 1000 / N - self.r_cpg) * k
        self.r_arr += (cn["gate"][:, :, 2] * 1000 / NG - self.r_arr) * k
        if c.learn:
            self.xt += self._pre - self.xt * 0.02
            self.yt += s_act - self.yt * 0.02
        self.last_step += 1
        if self.t % 10 == 9:
            self._body(0.010)
        self.t += 1

    # ---- 体（10msごと） ----
    def _body(self, dt: float) -> None:
        c, M, g = self.cfg, self.M, self.g
        # 足のリズムが切り替わったら1歩
        lead = self.r_cpg.argmax(1)
        d = np.abs(self.r_cpg[:, 0] - self.r_cpg[:, 1])
        sw = (lead != self.foot) & (d > 15) & (self.last_step > 180)
        self.step_ms[sw] = np.clip(self.last_step[sw], 250, 900)
        self.foot[sw] = lead[sw]
        self.steps[sw] = np.floor(self.steps[sw] + 1e-6) + 1
        self.last_step[sw] = 0
        moving = self.last_step < self.step_ms * 1.4
        target = np.where(moving, c.stride / (self.step_ms / 1000), 0.0)
        self.speed += (target - self.speed) * dt / 0.15
        self.yaw += np.clip((self.r_mot[:, 0] - self.r_mot[:, 1]) / 60.0, -1, 1) * c.turn * dt
        # 大きく曲がるときは歩幅が縮む
        face = 1.0 - 0.75 * np.clip(np.abs(self.r_mot[:, 0] - self.r_mot[:, 1]) / 60.0, 0, 1)
        v = self.speed * face
        dx, dz = v * np.sin(self.yaw) * dt, v * np.cos(self.yaw) * dt
        # 人どうしは重ならない
        base = np.arange(M) // 4 * 4
        for s in range(1, 4):
            o = base + (self.who + s) % 4
            ex, ez = self.x - self.x[o], self.z - self.z[o]
            r = np.hypot(ex, ez) + 1e-3
            p = np.clip(0.6 - r, 0, None) * 2.0 * dt
            dx, dz = dx + ex / r * p, dz + ez / r * p
        # 壁：進めない向きの動きだけ止まる（こすって進む）
        okx = g.is_free(self.x + dx, self.z)
        self.x = np.where(okx, self.x + dx, self.x)
        okz = g.is_free(self.x, self.z + dz)
        self.z = np.where(okz, self.z + dz, self.z)
        self.blocked += (~(okx & okz))
        self.vel = v

        # していること：到着の細胞が発火している行動
        arr = self.r_arr.argmax(1)
        self.doing = np.where(self.r_arr[np.arange(M), arr] > 20, arr, -1)
        L = self.level
        before = (L ** 2).sum(1)
        relief = np.zeros((M, Q), np.float32)
        for k, q in ((EAT, 0), (SLEEP, 1), (FRIEND, 2), (CAT, 3), (BOOK, 3)):
            relief[:, q] += (self.doing == k) / c.relief[q]
        # 話しかけられた側も、少しさみしさがとける（自分で選んだ行動ではないので、本人の学習には使わない）
        passive = np.zeros(M, bool)
        for s in range(1, 4):
            o = base + (self.who + s) % 4
            passive |= (self.doing[o] == FRIEND) & (np.hypot(self.x - self.x[o], self.z - self.z[o]) < 1.4)
        L2 = np.maximum(L - relief * dt, 0.0)
        r = (before - (L2 ** 2).sum(1)) / dt
        L2[:, 2] = np.maximum(L2[:, 2] - (passive & (self.doing != FRIEND)) * 0.5 / c.relief[2] * dt, 0)
        rise = np.array([1 / x for x in c.rise], np.float32)
        L2 += rise * (1 - L2) * dt          # 満ちるほど増え方がゆるむ
        L2[:, 1] += np.minimum(v / 1.4, 1.2) / c.walk_tired * dt
        self.level = np.minimum(L2, 1.0)

        on = self.doing >= 0
        self.reward = np.where(on, r, 0.0)
        self.joy[:] = 0
        self.joy[np.arange(M), arr] = np.clip(self.reward / 0.05, 0, 1)
        self.dop = np.where(on, r - self.rbar, 0.0).astype(np.float32)
        self.rbar += np.where(on, (r - self.rbar) * dt * 1000 / (c.tau_rbar / 6), 0.0).astype(np.float32)
        if c.learn:
            e = self.elig
            if self.t % 20 == 19:       # 跡は2秒かけて薄れるので、更新は20msごとで足りる
                e *= 1 - 20.0 / c.tau_e
                e += self.xt[:, :, None] * self.yt[:, None, :] * (20.0 / c.tau_e)
            dop = self.dop
            if c.shuffle:
                dop = np.roll(dop, 4)
            i = np.flatnonzero(dop)     # 結果が出ている個体だけ
            if i.size:
                self.w[i] = np.clip(self.w[i] + c.lr * dop[i, None, None] * e[i], 0.0, c.w_max)
            if self.t % 1000 == 999:
                # 1個のニューロンが出せるシナプスの総量は一定（どれかを強めた分、ほかが弱まる）
                self.w *= c.w0 * A * N / self.w.sum(2, keepdims=True)
                np.clip(self.w, 0.0, c.w_max, out=self.w)

    def weights(self) -> np.ndarray:
        """欲求 × 行動 の結合の平均 [個体, 欲求, 行動]"""
        return self.w.reshape(self.M, Q, N, A, N).mean(axis=(2, 4))

    _pre = None
