"""小さな回路を名前つきの集団で組み立てるための道具。

brain/engine の LIF をそのまま使う。集団ごとに性質（疲れやすさ・ゆらぎ）を変えられるよう、
LIF は集団ごとに作り、結合だけは1つの大きな行列にまとめる（計算を速くするため）。

    c = Circuit(inputs={"sonar": 32, "retina": 1536})
    c.add("前進", 20, drive=17.0)
    c.connect("sonar", "前進", w=-3.0, pre=slice(16, 32))   # 近いぞ細胞 → 前進を止める
    spikes = c.step({"sonar": s, "retina": r})               # 1ms 進める
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # リポジトリの一番上（brain/ がある所）
from brain.engine.lif import LIF, LIFParams  # noqa: E402


class Circuit:
    def __init__(self, inputs: dict[str, int], dt: float = 1.0,
                 rng: np.random.Generator | None = None) -> None:
        self.dt = dt
        self.rng = rng or np.random.default_rng()
        self.in_slices: dict[str, slice] = {}
        k = 0
        for name, n in inputs.items():
            self.in_slices[name] = slice(k, k + n)
            k += n
        self.n_in = k
        self.pops: dict[str, LIF] = {}
        self.slices: dict[str, slice] = {}
        self.drive: dict[str, float] = {}
        self.n = 0
        self._edges_in: list[tuple] = []
        self._edges_rec: list[tuple] = []
        self.w_in: np.ndarray | None = None
        self.w_rec: np.ndarray | None = None
        self.spikes = np.zeros(0, dtype=bool)
        self.extra_drive: dict[str, float] = {}

    def add(self, name: str, n: int, drive: float = 0.0, **lif_kw) -> None:
        p = LIFParams(**lif_kw)
        self.pops[name] = LIF(n, p, self.dt, self.rng)
        self.slices[name] = slice(self.n, self.n + n)
        self.drive[name] = drive
        self.n += n

    def connect(self, src: str, dst: str, w: float | np.ndarray, p: float = 1.0,
                pre: slice | np.ndarray | None = None) -> None:
        """src（入力か集団）→ dst（集団）。w は1本あたりの強さ（負なら抑制）。

        w に行列を渡すと、その形（src の数 × dst の数）のまま使う。
        p は結合のある確率（まばらな結合）。pre で src の一部だけを使える。
        """
        if self.w_in is not None:
            raise RuntimeError("build() の後には結合を足せない")
        kind = "in" if src in self.in_slices else "rec"
        (self._edges_in if kind == "in" else self._edges_rec).append((src, dst, w, p, pre))

    def build(self) -> None:
        self.w_in = np.zeros((self.n_in, self.n), dtype=np.float32)
        self.w_rec = np.zeros((self.n, self.n), dtype=np.float32)
        for edges, mat, sl in ((self._edges_in, self.w_in, self.in_slices),
                               (self._edges_rec, self.w_rec, self.slices)):
            for src, dst, w, p, pre in edges:
                rows = np.arange(sl[src].start, sl[src].stop)
                if pre is not None:
                    rows = rows[pre]
                cols = np.arange(self.slices[dst].start, self.slices[dst].stop)
                if np.ndim(w) == 0:
                    block = np.full((rows.size, cols.size), w, dtype=np.float32)
                else:
                    block = np.asarray(w, dtype=np.float32)
                    assert block.shape == (rows.size, cols.size), (src, dst, block.shape)
                if p < 1.0:
                    block = block * (self.rng.random(block.shape) < p)
                if src == dst:
                    np.fill_diagonal(block, 0.0)
                mat[np.ix_(rows, cols)] += block
        self.spikes = np.zeros(self.n, dtype=bool)

    def step(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        if self.w_in is None:
            self.build()
        x = np.zeros(self.n_in, dtype=bool)
        for name, s in inputs.items():
            x[self.in_slices[name]] = s
        cur = np.zeros(self.n, dtype=np.float32)
        idx = np.flatnonzero(x)
        if idx.size:
            cur += self.w_in[idx].sum(axis=0)
        idx = np.flatnonzero(self.spikes)
        if idx.size:
            cur += self.w_rec[idx].sum(axis=0)
        out = np.empty(self.n, dtype=bool)
        for name, pop in self.pops.items():
            sl = self.slices[name]
            pop.receive(cur[sl])
            d = self.drive[name] + self.extra_drive.get(name, 0.0)
            out[sl] = pop.step(d)
        self.spikes = out
        return out

    def get(self, name: str, spikes: np.ndarray | None = None) -> np.ndarray:
        s = self.spikes if spikes is None else spikes
        return s[self.slices[name]]
