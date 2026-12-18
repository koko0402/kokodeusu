"""センサーの値をスパイク（発火の列）に変える符号化器。

人工脳の回路は 1ms きざみで動くが、センサーは遅い（カメラ 30コマ/秒、
超音波 20回/秒、マイク 16ms ごとのかたまり）。そこで各符号化器は

    update(センサーの値)   … 新しい値が届いたときに呼ぶ
    step()                 … 1ms ごとに呼ぶ。そのミリ秒に発火するニューロンを返す

の2つを持つ。どれも「生き物の感覚器のまねをした仮説の設計」で、
生き物と同じ数値であることは確かめていない。

  RetinaEncoder  … 網膜（イベントカメラ式）。明るさが変わった画素だけが発火する
  SonarEncoder   … 超音波の距離を「距離の場所細胞」と「近いぞ細胞」で表す
  CochleaEncoder … 蝸牛。周波数帯ごとの音の大きさの「変化」を発火率にする
"""

from __future__ import annotations

import numpy as np


def _block_mean(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """画像を out_h × out_w に縮める（ブロック平均）。端数の行・列は捨てる。"""
    h, w = img.shape[:2]
    if img.ndim == 3:  # カラーなら明るさだけにする
        img = img[..., :3].mean(axis=2)
    bh, bw = h // out_h, w // out_w
    img = img[: bh * out_h, : bw * out_w].astype(np.float32)
    return img.reshape(out_h, bh, out_w, bw).mean(axis=(1, 3))


class RetinaEncoder:
    """網膜の ON 細胞・OFF 細胞のまね（DVS＝イベントカメラと同じ考え方）。

    画素ごとに「最後に発火したときの明るさ（対数）」を覚えておき、
    いまの明るさがそこから threshold 以上明るくなれば ON、暗くなれば OFF が発火する。
    止まっている景色は発火しないので、動くものだけが目に入る。

    出力ニューロンの並び：[ON の H×W 個, OFF の H×W 個]（行優先）
    """

    def __init__(self, width: int = 32, height: int = 24, threshold: float = 0.15,
                 frame_ms: float = 33.0, max_events_per_pixel: int = 3,
                 rng: np.random.Generator | None = None) -> None:
        self.w, self.h = width, height
        self.n = 2 * width * height
        self.threshold = threshold
        self.frame_ms = frame_ms
        self.max_ev = max_events_per_pixel
        self.rng = rng or np.random.default_rng()
        self.ref: np.ndarray | None = None
        self._queue: list[np.ndarray] = []  # これから先の各ミリ秒に出すスパイク
        self.last_events = np.zeros(self.n, dtype=np.int32)

    def update(self, frame: np.ndarray) -> None:
        """カメラの1コマ（グレースケールかカラー、大きさは自由）を受け取る。"""
        small = _block_mean(np.asarray(frame), self.h, self.w)
        logi = np.log1p(small)  # 網膜は明るさの「比」に反応する
        if self.ref is None:
            self.ref = logi.copy()
            return
        diff = logi - self.ref
        # 何段ぶん変わったか。明るさが大きく変わった画素ほど何回も発火する
        steps = np.clip(np.floor(np.abs(diff) / self.threshold), 0, self.max_ev).astype(np.int32)
        self.ref += np.sign(diff) * steps * self.threshold
        on = np.where(diff > 0, steps, 0).ravel()
        off = np.where(diff < 0, steps, 0).ravel()
        counts = np.concatenate([on, off])
        self.last_events = counts
        # 1コマ分のイベントを次のコマまでの各ミリ秒にばらして並べる
        n_ms = max(1, int(round(self.frame_ms)))
        q = np.zeros((n_ms, self.n), dtype=bool)
        idx = np.flatnonzero(counts)
        for k in range(1, self.max_ev + 1):
            sel = idx[counts[idx] >= k]
            if sel.size:
                # k 回目の発火は k 番目の時間帯に置く（同じ画素の発火が同じミリ秒に重ならない）
                seg = n_ms / self.max_ev
                when = ((k - 1) * seg + self.rng.random(sel.size) * seg).astype(int)
                q[np.minimum(when, n_ms - 1), sel] = True
        self._queue = list(q)

    def step(self) -> np.ndarray:
        if self._queue:
            return self._queue.pop(0)
        return np.zeros(self.n, dtype=bool)


class SonarEncoder:
    """超音波距離センサー（HC-SR04）の値を2種類の細胞で表す。

    ・距離の場所細胞 n_place 個：それぞれ好きな距離があり、そこに近いほど速く発火する
      （対数の目盛りでならべる。近くは細かく、遠くはおおざっぱに区別する）
    ・近いぞ細胞 n_near 個：danger_cm より近いと発火しはじめ、近いほど激しく発火する
      （ぶつかりそうなときの「ひやっ」とする信号。脳幹の回避反射の入力）

    出力ニューロンの並び：[場所細胞 n_place 個, 近いぞ細胞 n_near 個]
    距離が測れなかったとき（None や範囲外）は何も発火しない。
    """

    def __init__(self, n_place: int = 16, n_near: int = 16, d_min: float = 2.0,
                 d_max: float = 200.0, danger_cm: float = 30.0, max_rate_hz: float = 200.0,
                 dt: float = 1.0, rng: np.random.Generator | None = None) -> None:
        self.n_place, self.n_near = n_place, n_near
        self.n = n_place + n_near
        self.d_min, self.d_max = d_min, d_max
        self.danger_cm = danger_cm
        self.p_max = max_rate_hz * dt / 1000.0
        self.rng = rng or np.random.default_rng()
        self.centers = np.linspace(np.log(d_min), np.log(d_max), n_place)
        self.sigma = (self.centers[1] - self.centers[0]) * 1.0
        self.rates = np.zeros(self.n, dtype=np.float32)  # 各ニューロンの発火確率／ms
        self.distance: float | None = None

    def update(self, distance_cm: float | None) -> None:
        self.distance = distance_cm
        if distance_cm is None or not (self.d_min <= distance_cm <= self.d_max * 1.5):
            self.rates[:] = 0
            return
        x = np.log(np.clip(distance_cm, self.d_min, self.d_max))
        place = np.exp(-0.5 * ((x - self.centers) / self.sigma) ** 2)
        closeness = np.clip(1.0 - distance_cm / self.danger_cm, 0.0, 1.0)
        # 近いぞ細胞はしきい値をずらして並べる（近いほど多くの細胞が加わる＝集団で強さを表す）
        th = (np.arange(self.n_near) + 0.5) / self.n_near * 0.8
        near = np.clip((closeness - th) / 0.2, 0.0, 1.0)
        self.rates[: self.n_place] = place * self.p_max
        self.rates[self.n_place:] = near * self.p_max

    def step(self) -> np.ndarray:
        return self.rng.random(self.n) < self.rates

    @property
    def closeness(self) -> float:
        """0（安全）〜1（ぶつかる寸前）。デバッグ表示用。"""
        if self.distance is None:
            return 0.0
        return float(np.clip(1.0 - self.distance / self.danger_cm, 0.0, 1.0))


class CochleaEncoder:
    """蝸牛と聴神経のまね。

    音のかたまり（16ms ぶん）を周波数帯 n_bands 個に分け、帯ごとの大きさ（対数）を出す。
    聴神経は鳴り始めに強く発火し、鳴り続けると慣れて弱くなる（順応）。そこで
    「いまの大きさ − ゆっくり追いかける平均」を発火率にする。

    出力ニューロンの並び：帯ごとに cells_per_band 個ずつ（低い音から順）
    マイク1本では音の方向はわからない（方向には2本必要。README 参照）。
    """

    def __init__(self, n_bands: int = 16, cells_per_band: int = 4, fs: int = 16000,
                 f_min: float = 100.0, f_max: float = 7000.0, adapt_ms: float = 300.0,
                 block_ms: float = 16.0, gain: float = 0.5, max_rate_hz: float = 300.0,
                 floor_db: float = -60.0, dt: float = 1.0,
                 rng: np.random.Generator | None = None) -> None:
        self.n_bands, self.cpb = n_bands, cells_per_band
        self.n = n_bands * cells_per_band
        self.fs = fs
        self.p_max = max_rate_hz * dt / 1000.0
        self.gain = gain
        self.floor_db = floor_db
        self.alpha = 1.0 - np.exp(-block_ms / adapt_ms)
        self.rng = rng or np.random.default_rng()
        # メル尺度（人の耳の感じ方に近い目盛り）で帯の境目を決める
        mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
        imel = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
        self.edges = imel(np.linspace(mel(f_min), mel(f_max), n_bands + 1))
        self.mean_db: np.ndarray | None = None
        self.level_db = np.full(n_bands, floor_db, dtype=np.float32)
        self.rates = np.zeros(self.n, dtype=np.float32)

    def band_levels(self, samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim == 2:  # ステレオなら平均
            x = x.mean(axis=1)
        x = x * np.hanning(x.size).astype(np.float32)
        spec = np.abs(np.fft.rfft(x)) ** 2 / max(1, x.size)
        freqs = np.fft.rfftfreq(x.size, 1.0 / self.fs)
        out = np.empty(self.n_bands, dtype=np.float32)
        for b in range(self.n_bands):
            m = (freqs >= self.edges[b]) & (freqs < self.edges[b + 1])
            e = spec[m].sum() if m.any() else 0.0
            out[b] = 10 * np.log10(e + 1e-12)
        return np.maximum(out, self.floor_db)

    def update(self, samples: np.ndarray) -> None:
        """マイクの音（-1〜1 の浮動小数、16ms ぶん程度）を受け取る。"""
        lv = self.band_levels(samples)
        self.level_db = lv
        if self.mean_db is None:
            self.mean_db = lv.copy()
        onset = np.clip((lv - self.mean_db) * self.gain / 10.0, 0.0, 1.0)  # 10dB 上がると最大の半分
        self.mean_db += self.alpha * (lv - self.mean_db)
        # 1つの帯の中の細胞はしきい値をずらして並べる（大きい変化ほど多くの細胞が発火）
        th = np.arange(self.cpb) / self.cpb * 0.6
        r = np.clip((onset[:, None] - th[None, :]) / 0.4, 0.0, 1.0)
        self.rates = (r.ravel() * self.p_max).astype(np.float32)

    def step(self) -> np.ndarray:
        return self.rng.random(self.n) < self.rates
