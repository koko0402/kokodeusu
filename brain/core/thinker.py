"""考える回路（P1）：概念の皮質 ＋ 考えの舞台（グローバル・ワークスペース）。

  概念の皮質 C
    概念1つ = K 個の LIF ニューロンの集団。
    集団の中どうしは弱くつながっていて、自分だけでは発火し続けられない。
    別の概念の集団との結合（連想）は、経験を聞かせたときのヘッブ則で育つ。

  考えの舞台 G（仮説 H1）
    概念ごとに Kg 個の小さな集団。中どうしは強くつながっていて、
    一度火がつくと燃え続ける（点火）。舞台全体には強い抑制がかかるので、
    同時に燃えられるのは1つだけ。燃えている間に疲れ（発火順応）がたまり、
    やがて消える。

  ループ（仮説 H2）
    C → G : 皮質で活発な概念が、舞台の候補になる
    G → C : 舞台で燃えている概念が皮質へ放送され、皮質の連想の結合を通して
            関係の深い概念を「下ごしらえ」する
    → 今の考えが疲れて消えると、下ごしらえされた次の概念が点火する。
      これが「入力がなくても考えが続く」しくみ、という仮説。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain.engine.lif import LIF, LIFParams
from brain.engine.projection import Projection


@dataclass
class ThinkerConfig:
    k: int = 20              # 皮質で概念1つに使うニューロン数
    kg: int = 10             # 舞台で概念1つに使うニューロン数
    # 皮質
    w_self_c: float = 1.0    # 集団の中の結合（概念集団1回の発火あたり）
    g_inh_c: float = 0.3    # 皮質全体の抑制
    noise_c: float = 2.5
    a_inc_c: float = 0.3
    # 舞台
    w_self_g: float = 12.0
    g_inh_g: float = 0.6
    noise_g: float = 2.5
    a_inc_g: float = 0.35
    tau_a_g: float = 300.0
    a2_inc_g: float = 0.1    # 飽き（長く考えた概念ほど、しばらく燃えにくくなる）
    tau_a2_g: float = 30000.0
    u_std: float = 0.02      # 短期抑圧：1回の発火で使う伝達物質の割合
    tau_rec: float = 800.0   # 伝達物質が回復する時定数 [ms]
    # 恒常性（よく舞台に上がる概念ほど、しきい値がゆっくり上がる）
    # Diehl & Cook (2015) の適応しきい値の考え方。0 で無効（P1 の結果を再現する設定）。
    homeo_eta: float = 0.0   # しきい値の動く速さ [mV / (Hz·ms)]
    homeo_tau_r: float = 60000.0  # 発火率を平均する時間 [ms]
    homeo_max: float = 4.0   # しきい値のずれの上限 [mV]
    # ループ
    w_cg: float = 3.0        # 皮質 → 舞台
    w_gc: float = 4.0        # 舞台 → 皮質（放送）
    # 連想の学習
    lr: float = 0.024
    w_max: float = 2.5
    col_cap: float = 300.0
    tau_trace: float = 60.0
    # 経験を聞かせるとき
    present_ms: int = 80
    gap_ms: int = 20
    drive_mv: float = 30.0
    tau_inh: float = 5.0
    seed: int = 0


class Thinker:
    def __init__(self, concepts: list[str], cfg: ThinkerConfig | None = None) -> None:
        self.cfg = c = cfg or ThinkerConfig()
        self.rng = np.random.default_rng(c.seed)
        self.concepts = list(concepts)
        self.index = {w: i for i, w in enumerate(self.concepts)}
        m = self.m = len(self.concepts)
        self.nc, self.ng = m * c.k, m * c.kg
        self.of_c = np.repeat(np.arange(m), c.k)    # 皮質ニューロン → 概念番号
        self.of_g = np.repeat(np.arange(m), c.kg)   # 舞台ニューロン → 概念番号
        self.C = LIF(self.nc, LIFParams(noise=c.noise_c, a_inc=c.a_inc_c, tau_a=300.0), rng=self.rng)
        self.G = LIF(self.ng, LIFParams(noise=c.noise_g, a_inc=c.a_inc_g, tau_a=c.tau_a_g,
                                                   a2_inc=c.a2_inc_g, tau_a2=c.tau_a2_g), rng=self.rng)
        mask = (self.of_c[:, None] != self.of_c[None, :]).astype(np.float32)  # 自分の集団の中は学習しない
        self.assoc = Projection(self.nc, self.nc, plastic=True, rule="hebb", lr=c.lr,
                                w_max=c.w_max, col_cap=c.col_cap, tau_trace=c.tau_trace, mask=mask)
        self.res_g = np.ones(self.ng, dtype=np.float32)  # 舞台のシナプスに残っている伝達物質
        self.rate_g = np.zeros(self.m, dtype=np.float32)   # 概念ごとの舞台の平均発火率 [Hz]
        self.theta_g = np.zeros(self.m, dtype=np.float32)  # 概念ごとのしきい値のずれ [mV]
        self.inh_c = 0.0
        self.inh_g = 0.0
        self._di = float(np.exp(-1.0 / c.tau_inh))
        # 実験で切り替えるスイッチ
        self.loop = True        # G → C の放送
        self.workspace = True   # 舞台そのもの
        self.noise_scale = 1.0

    # ---- 1ミリ秒 -----------------------------------------------------------
    def step(self, ext_c: np.ndarray | float = 0.0, learn: bool = False) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        sc, sg = self.C.spikes, self.G.spikes
        cnt_c = np.bincount(self.of_c[sc], minlength=self.m).astype(np.float32)
        # 舞台の出力は、残っている伝達物質の量だけ弱まる（短期抑圧）。
        # 燃え続けた考えは出力が細って、やがて自分を支えきれなくなる。
        cnt_g = np.bincount(self.of_g[sg], weights=self.res_g[sg], minlength=self.m).astype(np.float32)
        self.res_g[sg] -= c.u_std * self.res_g[sg]
        self.res_g += (1.0 - self.res_g) / c.tau_rec

        cur_c = c.w_self_c * cnt_c[self.of_c]
        if not learn:
            # 覚えている最中は、連想の結合を通る信号を止める。
            # 脳ではアセチルコリンが「覚えるモード」で皮質の再帰結合を弱めると
            # 考えられている（Hasselmo の説）。止めないと、覚えたばかりの連想が
            # 次の学習に混ざって、一部の概念に何でも結びつく「ハブ」ができてしまう。
            cur_c = cur_c + self.assoc.propagate(sc)
        if self.workspace and self.loop:
            cur_c = cur_c + c.w_gc * cnt_g[self.of_c]
        self.C.receive(cur_c)
        if self.workspace:
            self.G.receive(c.w_self_g * cnt_g[self.of_g] + c.w_cg * cnt_c[self.of_g])

        self.inh_c = self.inh_c * self._di + c.g_inh_c * sc.sum()
        self.inh_g = self.inh_g * self._di + c.g_inh_g * sg.sum()
        new_c = self.C.step(ext_c, self.inh_c, self.noise_scale)
        if self.workspace:
            bias = -self.theta_g[self.of_g] if c.homeo_eta else 0.0
            new_g = self.G.step(bias, self.inh_g, self.noise_scale)
            if c.homeo_eta:
                self._homeostasis(new_g)
        else:
            new_g = np.zeros(self.ng, dtype=bool)
        if learn:
            self.assoc.learn(new_c, new_c)
        return new_c, new_g

    def _homeostasis(self, new_g: np.ndarray) -> None:
        """よく燃える概念ほどしきい値を上げ、燃えない概念ほど下げる。

        基準は「全概念の平均」なので、ずれの合計はほぼ0のまま。舞台全体の
        燃えやすさは変えずに、出番の偏りだけをならす。時定数は数分で、
        1つの考え（数十ms）や飽き（30秒）よりずっと遅い。
        """
        c = self.cfg
        hz = np.bincount(self.of_g[new_g], minlength=self.m).astype(np.float32) * (1000.0 / c.kg)
        self.rate_g += (hz - self.rate_g) / c.homeo_tau_r
        self.theta_g += c.homeo_eta * (self.rate_g - self.rate_g.mean())
        np.clip(self.theta_g, -c.homeo_max, c.homeo_max, out=self.theta_g)

    def reset_activity(self) -> None:
        self.C.reset()
        self.G.reset()
        self.inh_c = self.inh_g = 0.0
        self.res_g[:] = 1.0
        self.rate_g[:] = 0
        self.theta_g[:] = 0
        self.assoc.x[:] = 0
        self.assoc.y[:] = 0

    # ---- 経験を聞かせる（連想の学習） ---------------------------------------
    def experience(self, episode: list[str]) -> None:
        c = self.cfg
        ws, self.workspace = self.workspace, False  # 聞いている間は考えない（知覚だけ）
        for w in episode:
            ext = np.zeros(self.nc, dtype=np.float32)
            ext[self.of_c == self.index[w]] = c.drive_mv
            for _ in range(c.present_ms):
                self.step(ext, learn=True)
            for _ in range(c.gap_ms):
                self.step(0.0, learn=True)
        for _ in range(200):  # 出来事の区切り：余韻を消す
            self.step(0.0, learn=False)
        self.assoc.x[:] = 0
        self.assoc.y[:] = 0
        self.workspace = ws

    def concept_assoc(self) -> np.ndarray:
        """概念どうしの連想の強さ（ニューロン単位の結合を概念単位にまとめたもの）。"""
        k = self.cfg.k
        return self.assoc.w.reshape(self.m, k, self.m, k).sum(axis=(1, 3)) / k

    # ---- 自由に考えさせる ---------------------------------------------------
    def run(self, ms: int, ext_fn=None, window: int = 20) -> dict:
        """ms ミリ秒動かし、window ミリ秒ごとに舞台で燃えている概念を記録する。"""
        c = self.cfg
        n_win = ms // window
        g_counts = np.zeros((n_win, self.m), dtype=np.float32)
        c_rate = np.zeros(n_win, dtype=np.float32)
        g_rate = np.zeros(n_win, dtype=np.float32)
        for wi in range(n_win):
            acc_g = np.zeros(self.m, dtype=np.float32)
            sc_tot = sg_tot = 0
            for t in range(window):
                ext = ext_fn(wi * window + t) if ext_fn else 0.0
                sc, sg = self.step(ext)
                if sg.any():
                    acc_g += np.bincount(self.of_g[sg], minlength=self.m)
                sc_tot += int(sc.sum())
                sg_tot += int(sg.sum())
            g_counts[wi] = acc_g
            c_rate[wi] = sc_tot / self.nc / window * 1000
            g_rate[wi] = sg_tot / self.ng / window * 1000
        hz = g_counts / c.kg / window * 1000  # 概念ごとの舞台の発火率 [Hz]
        winner = np.where(hz.max(axis=1) >= 40.0, hz.argmax(axis=1), -1)
        return {"winner": winner, "g_hz": hz, "c_rate": c_rate, "g_rate": g_rate, "window": window}
