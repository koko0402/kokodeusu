"""身体と「考える回路・感情」をつなぐ（P3 の2歩目）。

脳幹の反射（brainstem.py）の上に、次の3つを足す。

  ① 知覚 → 概念   カメラの色・超音波・バンパー・感圧センサーから、P1 の考える回路（Thinker）の
                  概念集団を直接駆動する。「赤い物が見えた」で〈赤〉の集団が発火する（記号接地）。
  ② 感情          〈痛い〉の集団の発火 → 怖さ（ノルアドレナリンのつもり）
                  〈うれしい〉の集団の発火 → 喜び（ドーパミンのつもり）
                  感情は概念の「発火」から作るので、本物の痛みでも、思い出した痛みでも同じように怖くなる。
  ③ 感情 → 行動   怖さ：危険の集団を後押し・近づくのを止める・首振りを再開（目をそらす）
                  喜び：近づく集団を後押し
                  色の付いた物があると、生まれつきの好奇心で近づく（首を物に向け、体を首の向きへ）

学習（記憶）は Thinker の連想の結合（ヘッブ則）だけ。行動の配線そのものは学習しない。
  ・覚えるのは「痛い」「心地よい」が実際に来ている間だけ（仮説：情動が強いときだけ覚える。
    扁桃体が海馬・皮質の可塑性を強める、という知見を単純化したもの）
  ・覚えている間は連想を通る信号を止める（thinker.py と同じアセチルコリンの仮説）

つまり「赤い物にぶつかって痛かった」が〈赤〉―〈痛い〉の結合として残り、次に赤い物を見ると
〈痛い〉が少し発火して怖くなり、ぶつかる前に避ける──が起きるかを試すための回路。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402

from .brainstem import N, Brainstem, Switches  # noqa: E402
from .motor import MotorDecoder  # noqa: E402
from .world import World  # noqa: E402

CONCEPTS = ["赤", "青", "壁", "近い", "広い", "痛い", "うれしい"]
SIDE_CONCEPTS = CONCEPTS + ["左", "右"]   # 実験D（隠れた物を覚えて探す）で使う
N_SECT = 8      # 色の方向は8つに分ける（上丘と同じ）
K_COL = 10      # 1方向・1色あたりの色細胞の数


class ColorEncoder:
    """カラー画像 → 「どの方向に何色がどれだけあるか」の色細胞（赤・青 × 8方向 × 10個）。

    網膜の錐体と、色に反応する V4 の細胞をまとめて単純にしたもの。止まっている物にも反応する
    （網膜の ON/OFF は変化にしか反応しないので、止まった物の色はこちらで受け持つ）。
    """

    def __init__(self, rng: np.random.Generator, max_p: float = 0.2) -> None:
        self.rng = rng
        self.n = 2 * N_SECT * K_COL
        self.frac = np.zeros((2, N_SECT), dtype=np.float32)   # 方向ごとの色の割合
        self.total = np.zeros(2, dtype=np.float32)            # 画面全体の色の割合
        self.max_p = max_p

    def update(self, rgb: np.ndarray) -> None:
        f = rgb.astype(np.int16)
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        red = (r > g + 50) & (r > b + 50)
        blue = (b > r + 50) & (b > g + 40)
        w = rgb.shape[1]
        sect = (np.arange(w) * N_SECT) // w
        for ci, m in enumerate((red, blue)):
            col = m.mean(axis=0)
            self.frac[ci] = np.bincount(sect, weights=col, minlength=N_SECT) / np.bincount(sect, minlength=N_SECT)
            self.total[ci] = m.mean()

    def step(self) -> np.ndarray:
        p = np.repeat(np.clip(self.frac / 0.3, 0, 1).ravel() * self.max_p, K_COL)
        return self.rng.random(self.n) < p


@dataclass
class MindSwitches:
    learn: bool = True           # 体験で連想を覚える
    recall: bool = True          # 覚えた連想を使う（見た物から〈痛い〉〈うれしい〉を思い出す）
    emotion_motor: bool = True   # 感情を行動につなぐ
    curiosity: bool = True       # 色の付いた物に近づく好奇心
    gate_by_emotion: bool = True # 覚えるのは痛い・心地よいが来ている間だけ（False なら物が見えている間ずっと）
    think: bool = True           # 考えの舞台（P1 のワークスペース）を動かす
    hold: bool = False           # 見ていた物が見えなくなったら、舞台の考えを疲れさせずに燃やし続ける（実験D）
    hold_refresh: bool = True    # ゲートを閉じる瞬間に、燃えている考えを入れ直す


class Mind:
    def __init__(self, sw: MindSwitches | None = None, seed: int = 0,
                 bs_sw: Switches | None = None, side_memory: bool = False) -> None:
        """side_memory=True で〈左〉〈右〉（色の付いた物が見えた側）の概念を足し、
        その発火で「その側へ寄る」ようにする（実験D）。"""
        self.side_memory = side_memory
        concepts = SIDE_CONCEPTS if side_memory else CONCEPTS
        self.sw = sw or MindSwitches()
        self.rng = np.random.default_rng(seed + 1000)
        self.color = ColorEncoder(self.rng)
        # この実験では首を前に固定する（カメラの向き＝体の向き）。色の方向から体の曲がる向きへの配線を
        # 単純にするため。首を振りながら近づくには、首の角度と色の方向を足し合わせる回路が要る（次の課題）
        self.bs = Brainstem(bs_sw or Switches(scan=False, orient=False), seed=seed,
                            extra_inputs={"color": self.color.n}, extend=self._extend)
        # P1 の設定は「短い経験を何度も聞かせる」ためのもの。身体では同じ物を何秒も見続けるので、
        # 学習を 1/30 にゆっくりにし、1本・合計の上限も下げる（上げたままだと皮質全体が発火し続けた）
        cfg = ThinkerConfig(seed=seed, k=20, kg=10, lr=0.0015, w_max=2.0, col_cap=40.0, g_inh_c=0.45)
        self.th = Thinker(concepts, cfg)
        if not self.sw.recall:
            self.th.assoc.propagate = lambda pre: 0.0   # 覚えはするが、思い出す道を切る
        self.ci = {w: i for i, w in enumerate(concepts)}
        self.lr_base = cfg.lr
        self.lr_pain = cfg.lr * 4.0
        self.hetero = 0.002
        self.side_gain = 6.0
        self.hold_max = 6.0
        self._seen_ms = 1
        self._hold_ms = -1
        self._u_std = cfg.u_std
        self._w_cg = cfg.w_cg
        self._w_self_g = cfg.w_self_g
        self.holding = False
        self.held = None
        self.g_rate = np.zeros(len(concepts))
        self.drive = np.zeros(len(concepts), dtype=np.float32)   # 概念ごとの感覚からの駆動 [mV]
        self.c_rate = np.zeros(len(concepts), dtype=np.float32)  # 皮質の概念ごとの発火率 [Hz]（なめらかにした値）
        self.fear = 0.0
        self.joy = 0.0
        self.pain_in = False
        self.soft_in = False
        self.learning_ms = 0
        self._dr = float(np.exp(-1.0 / 150.0))
        self.steer = MotorDecoder(N, max_rate_hz=100.0)
        self.flee = MotorDecoder(N, max_rate_hz=100.0)
        self.steer_gain = 0.3

    # ---- 脳幹に足す集団（build の前に呼ばれる） ----
    def _extend(self, c, bs: Brainstem) -> None:
        # 色細胞の並び：[赤 8方向 × 10, 青 8方向 × 10]。方向 0 が画面の左端
        sect = np.tile(np.repeat(np.arange(N_SECT), K_COL), 2)
        one = np.ones((1, N), dtype=np.float32)
        left = (sect < N_SECT // 2).astype(np.float32)[:, None] * one
        right = 1.0 - left
        side_l = (sect <= 2).astype(np.float32)[:, None] * one   # 寄るは「端に見える」ときだけ曲がる。
        side_r = (sect >= 5).astype(np.float32)[:, None] * one   # 真ん中に見えていればまっすぐ進む
        c.add("近づく", N, noise=1.0, tau_a=2000.0, a_inc=0.12, tau_a2=20000.0, a2_inc=0.02)
        # 寄る：色が見える側へ曲がる（ブライテンベルクの「好き」の配線）
        # 逃げる：色が見える側と反対へ曲がる（「怖い」の配線）。ふだんは発火しないくらいの入力しかなく、
        #         怖さの後押しがあって初めて発火する
        for name in ("寄る左", "寄る右", "逃げる左", "逃げる右"):
            c.add(name, N, noise=1.0)
        if self.sw.curiosity:
            c.connect("color", "近づく", 0.8)
        c.connect("color", "寄る左", side_l * 0.9)
        c.connect("color", "寄る右", side_r * 0.9)
        c.connect("color", "逃げる左", right * 0.9)
        c.connect("color", "逃げる右", left * 0.9)
        for f in ("逃げる左", "逃げる右"):   # 逃げたいときは近づく・寄るを止める
            for t in ("近づく", "寄る左", "寄る右"):
                c.connect(f, t, -3.0)
        for a, b in (("寄る左", "寄る右"), ("逃げる左", "逃げる右")):
            c.connect(a, b, -3.0)
            c.connect(b, a, -3.0)
        # 近づきたい間は、超音波の「危ない」を弱める（触って確かめに行く）。バンパーの痛みは弱めない
        c.connect("近づく", "危険", -2.0)
        c.connect("近づく", "下がる", -0.6)
        c.connect("近づく", "前進", 0.6)
        c.connect("bumper", "近づく", -2.0)
        c.connect("bumper", "寄る左", -2.0)
        c.connect("bumper", "寄る右", -2.0)

    # ---- センサー ----
    def see(self, rgb: np.ndarray) -> None:
        gray = (rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)
        self.bs.see(gray)
        self.color.update(rgb)
        # 概念を駆動するのは画面の真ん中（8方向のうち中央の4つ）にある色だけ。
        # 「注目している物」の色だけが〈赤〉〈青〉になる（端に映っている物は覚えない・思い出さない）
        r, b = self.color.frac[:, 2:6].mean(axis=1)
        # 大きく見えるほど強く（遠くの小さな赤でも少しは〈赤〉が発火する）
        self.drive[self.ci["赤"]] = 30.0 * min(1.0, np.sqrt(r / 0.3))
        self.drive[self.ci["青"]] = 30.0 * min(1.0, np.sqrt(b / 0.3))
        if self.side_memory:   # 色の付いた物が画面の左端・右端（8方向のうち端の3つ）にあるか
            f = self.color.frac.sum(axis=0)
            self.drive[self.ci["左"]] = 30.0 * min(1.0, np.sqrt(f[:3].mean() / 0.3))
            self.drive[self.ci["右"]] = 30.0 * min(1.0, np.sqrt(f[5:].mean() / 0.3))

    def ping(self, d: float | None) -> None:
        self.bs.ping(d)
        center = self.color.frac[:, 3:5].max()
        self.drive[self.ci["近い"]] = 22.0 if (d is not None and d < 35) else 0.0
        self.drive[self.ci["壁"]] = 22.0 if (d is not None and d < 60 and center < 0.05) else 0.0
        self.drive[self.ci["広い"]] = 20.0 if (d is None or d > 150) else 0.0

    def ping_body(self, d: float | None) -> None:
        self.bs.ping_body(d)

    def hear(self, x: np.ndarray) -> None:
        self.bs.hear(x)

    def touch(self, left: bool, right: bool, soft: bool) -> None:
        self.bs.touch(left, right)
        self.pain_in = bool(left or right)
        self.soft_in = bool(soft)
        # 痛みと心地よさは打ち消し合う（嫌な系と良い系の相互抑制）。痛い最中に〈うれしい〉は燃えない
        self.drive[self.ci["痛い"]] = 35.0 if self.pain_in else (-20.0 if self.soft_in else 0.0)
        self.drive[self.ci["うれしい"]] = 35.0 if self.soft_in else (-20.0 if self.pain_in else 0.0)

    def _update_hold(self) -> None:
        """作業記憶のゲート（仮説。前頭前野と基底核の「入れる／保つ」の切り替えを単純にしたもの）。

        色の付いた物が見えている間はゲートが開いていて、舞台の考えはふつうに疲れて移り変わる。
        見えていた物が見えなくなった瞬間にゲートを閉じ、舞台で燃えている考えの疲れと伝達物質の減りを止め、
        皮質から舞台への入力も止める（閉じている間は書きかえない）。
        すると、そのとき燃えていた考え（〈左〉など）が燃え続ける。また見えたら開く。最長 hold_max 秒。
        """
        vis = float(self.color.total.max()) > 0.005
        th = self.th
        if vis:
            self._seen_ms = 0
            self._hold_ms = -1
        elif self._hold_ms < 0 and self._seen_ms == 0:
            self._hold_ms = 0                 # いま見えなくなった
            # 閉じる瞬間に、いま舞台でいちばん燃えている考えを「入れ直す」（基底核が視床を通して
            # 前頭前野にもう一度書き込む、という PBWM モデルの考えを単純にしたもの）。
            # 見えている間に溜まった疲れを消さないと、閉じても 0.1 秒ほどで消えてしまった
            win = int(np.argmax(self.g_rate))
            if self.sw.hold_refresh:
                sel = th.of_g == win
                th.G.a[sel] = 0.0
                th.res_g[sel] = 1.0
            self.held = th.concepts[win]
        if not vis:
            self._seen_ms += 1
        holding = 0 <= self._hold_ms < self.hold_max * 1000
        if holding:
            self._hold_ms += 1
        th.G.p.a_inc = 0.0 if holding else th.cfg.a_inc_g
        th.cfg.u_std = 0.0 if holding else self._u_std
        # ゲートを閉じている間は、皮質から舞台への入力も止める（新しい感覚で上書きされないように）
        th.cfg.w_cg = 0.0 if holding else self._w_cg
        # 保っている間は舞台の中の結合を強める（ドーパミン D1 が前頭前野の持続発火を安定させる、という説の単純化）
        th.cfg.w_self_g = self._w_self_g * (1.6 if holding else 1.0)
        self.holding = holding

    # ---- 1ms ----
    def step(self) -> np.ndarray:
        th = self.th
        ext = self.drive[th.of_c]
        if self.sw.gate_by_emotion:
            learn = self.sw.learn and (self.pain_in or self.soft_in)
        else:
            learn = self.sw.learn and bool(self.color.total.max() > 0.01)
        self.learning_ms += int(learn)
        # 痛みは1〜2回で覚える（恐怖条件づけは1回でも成立する）。心地よさはゆっくり覚える。
        # 痛いときは反射ですぐ離れてしまい、触れている時間が短いので、その分も速くしてある
        self.th.assoc.lr = self.lr_pain if self.pain_in else self.lr_base
        # 覚えている間は考えの舞台を止める（thinker.experience と同じ。「感じている最中は考えない」）。
        # 舞台に上っていた別の概念が、たまたま今の体験と結びつくのを防ぐ
        th.workspace = self.sw.think and not learn
        if self.sw.hold:
            self._update_hold()
        sc, sg = th.step(ext, learn=learn)
        self.g_rate = self.g_rate * 0.95 + np.bincount(th.of_g[sg], minlength=th.m)
        if learn and self.hetero > 0:
            # ヘテロシナプス抑圧：後ろのニューロンが発火したとき、そのとき弱くしか発火していなかった
            # 前のニューロンからの結合を少し弱める。ヘッブ則だけだと「たまたま視野の端に少し映っていた物」
            # との結合も、何度も体験するうちに少しずつ育ってしまう（実際に〈赤〉と〈うれしい〉が結びついた）
            qi = np.flatnonzero(sc)
            if qi.size:
                weak = np.flatnonzero(th.assoc.x < 1.0)
                th.assoc.w[np.ix_(weak, qi)] *= (1.0 - self.hetero)
        cnt = np.bincount(th.of_c[sc], minlength=th.m).astype(np.float32)
        self.c_rate = self.c_rate * self._dr + (1 - self._dr) * cnt / th.cfg.k * 1000.0
        # 感情の強さ：〈痛い〉〈うれしい〉の発火率を 0〜1.5 に（扁桃体・腹側被蓋野の読み出しのつもり）
        self.fear = float(np.clip((self.c_rate[self.ci["痛い"]] - 1.0) / 10.0, 0, 1.5))
        self.joy = float(np.clip((self.c_rate[self.ci["うれしい"]] - 1.0) / 10.0, 0, 1.5))
        ed = self.bs.c.extra_drive
        # 行動に効くのは「良さ − 嫌さ」（価値）。〈近い〉のように痛い体験にも心地よい体験にも
        # 出てくる概念からは両方が少しずつ思い出されるので、差で決めないと何にでも怖がってしまった
        v = (self.joy - self.fear) if self.sw.emotion_motor else 0.0
        good, bad = max(v, 0.0), max(-v, 0.0)
        cur = 2.0 if self.sw.curiosity else -10.0
        # 嫌さは「逃げる」だけを後押しする。逃げるは色の付いた物が見えているときしか発火しないので、
        # 何も見えていないときにふと痛みを思い出しても（考えの舞台に〈痛い〉が上っても）動きは変わらない
        ed["近づく"] = 10.0 * good
        ed["寄る左"] = ed["寄る右"] = cur + 8.0 * good
        if self.side_memory:
            # 〈左〉〈右〉が皮質で燃えていれば、何も見えていなくてもその側へ寄る（覚えている方へ探しに行く）
            ed["寄る左"] += self.side_gain * max(self.c_rate[self.ci["左"]] - 2.0, 0.0) / 10.0
            ed["寄る右"] += self.side_gain * max(self.c_rate[self.ci["右"]] - 2.0, 0.0) / 10.0
        ed["逃げる左"] = ed["逃げる右"] = -25.0 + 40.0 * bad
        out = self.bs.step(0.001, extra_in={"color": self.color.step()})
        g = lambda k: self.bs.c.get(k, out)  # noqa: E731
        self.bs.steer_bias = self.steer_gain * (self.steer.step(g("寄る左"), g("寄る右"))
                                                + self.flee.step(g("逃げる左"), g("逃げる右")))
        return out


REC = ["近づく", "危険", "曲がる左", "曲がる右", "下がる", "前進"]


def live(world: World, mind: Mind, seconds: float, log_every_ms: int = 50) -> dict:
    """仮想の部屋で暮らす（時間割は simrun.run と同じ。カメラはカラー）。"""
    n_ms = int(seconds * 1000)
    keys = ["t", "x", "y", "fear", "joy", "red", "blue", "sonar", "contact", "learn", "winner"]
    log = {k: [] for k in keys}
    crate = []
    d = None
    t0 = time.perf_counter()
    gwin = np.zeros(mind.th.m)
    for ms in range(n_ms):
        if ms % 60 == 0:
            d = world.sonar()
            mind.ping(d)
        if ms % 60 == 30:
            mind.ping_body(world.sonar(on_head=False))
        if ms % 33 == 0:
            mind.see(world.camera_rgb())
        if ms % 16 == 0:
            mind.hear(world.microphone())
        if ms % 5 == 0:
            mind.touch(*world.bumpers(), world.soft_touch())
        mind.step()
        sg = mind.th.G.spikes
        if sg.any():
            gwin += np.bincount(mind.th.of_g[sg], minlength=mind.th.m)
        if ms % 20 == 0:
            b = mind.bs
            world.set_servos(b.pan_servo.angle, b.left.speed, b.right.speed)
        if ms % 5 == 4:
            world.step(0.005)
        if ms % log_every_ms == 0:
            r = world.robot
            log["t"].append(ms / 1000)
            log["x"].append(r.x)
            log["y"].append(r.y)
            log["fear"].append(mind.fear)
            log["joy"].append(mind.joy)
            log["red"].append(float(mind.color.total[0]))
            log["blue"].append(float(mind.color.total[1]))
            log["sonar"].append(np.nan if d is None else d)
            log["contact"].append({"hard": 1, "soft": 2}.get(world.contact_kind, 0) if r.touching else 0)
            log["learn"].append(mind.learning_ms)
            hz = gwin / mind.th.cfg.kg / log_every_ms * 1000
            log["winner"].append(int(hz.argmax()) if hz.max() >= 40 else -1)
            gwin[:] = 0
            crate.append(mind.c_rate.copy())
    out = {k: np.asarray(v) for k, v in log.items()}
    out["c_rate"] = np.asarray(crate)
    out["wall_s"] = time.perf_counter() - t0
    out["contacts"] = dict(world.contacts)
    return out


def contact_events(contact: np.ndarray, kind: int) -> np.ndarray:
    """ログから「触れ始めた時刻のインデックス」を取り出す。"""
    m = contact == kind
    return np.flatnonzero(m & ~np.concatenate([[False], m[:-1]]))


def approach_test(mind: Mind, color: str, trial: int, seconds: float = 8.0,
                  color_kind: dict | None = None) -> dict:
    """テスト：目の前 約60cm に色の箱を1つ置いて、近づくか・避けるかを見る（学習は止める）。

    動物実験の「選好テスト」と同じ考え方。箱の位置は trial ごとに少し左右にずらす。
    """
    w = World(seed=10_000 + trial, size=2.2, n_boxes=0, with_person=False, color_kind=color_kind)
    off = (-0.18, 0.0, 0.18)[trial % 3]
    w.robot.x, w.robot.y, w.robot.th = 0.5, 1.1, 0.0
    w.add_box(1.1, 1.1 - 0.11 + off, 0.22, color)
    learn = mind.sw.learn
    mind.sw.learn = False
    mind.th.reset_activity()
    mind.bs.left.speed = mind.bs.right.speed = 0.0
    o = live(w, mind, seconds, log_every_ms=20)
    mind.sw.learn = learn
    b = w.boxes[-1]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    dist = np.hypot(o["x"] - cx, o["y"] - cy) - 0.11 - 0.08
    seen = o["red" if color == "red" else "blue"] > 0.01
    return {"touched": bool((o["contact"] > 0).any()), "min_dist": float(max(dist.min(), 0.0)),
            "fear": float(o["fear"][seen].mean()) if seen.any() else 0.0,
            "joy": float(o["joy"][seen].mean()) if seen.any() else 0.0,
            "x": o["x"], "y": o["y"], "box": b}
