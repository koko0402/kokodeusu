"""箱庭の地図と、体が場所から受け取る「においの向き」。

hakoniwa/world.js と同じ壁・家具の配置（data/hakoniwa_map.json）を使う。
場所の情報は座標としては脳に渡さない。においが壁を回り込み、戸口を通って広がると考え、
「どちらを向くと濃くなるか」と「濃さ（＝歩いて行く距離）」だけを感覚として渡す。

座標は箱庭と同じ：x は右、z は手前、向き yaw は進む方向が (sin yaw, cos yaw)。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLACES = ["食卓", "寝床", "友だち", "猫", "本棚"]
FAR = 200.0


class Garden:
    def __init__(self, path: Path | None = None, cache: Path | None = None) -> None:
        d = json.loads((path or ROOT / "data/hakoniwa_map.json").read_text())
        self.x0, self.z0, self.cell, self.nx, self.nz = d["x0"], d["z0"], d["cell"], d["nx"], d["nz"]
        self.free = np.array([[c == "." for c in r] for r in d["rows"]])
        cat = [[-0.4, 6.8], [0.8, 6.9], [0.9, 8.0], [-0.5, 8.0]]
        self.spots = np.array([[s[:2] for s in d["dining"]], d["beds"], [[0, 0]] * 4, cat,
                               [s[:2] for s in d["stools"]]], dtype=np.float32)   # (場所, 個体, xz)
        self.dist = self._all_distances(cache or ROOT / "results/garden_dist.npy")
        self.spot_cell = np.array([[self.nearest_cell(*p) for p in row] for row in self.spots])
        self.free_xz = np.argwhere(self.free)[:, ::-1] * self.cell + [self.x0 + self.cell / 2, self.z0 + self.cell / 2]

    def cell_of(self, x, z):
        i = np.clip(((np.asarray(x) - self.x0) / self.cell).astype(int), 0, self.nx - 1)
        j = np.clip(((np.asarray(z) - self.z0) / self.cell).astype(int), 0, self.nz - 1)
        return j * self.nx + i

    def is_free(self, x, z):
        m = 0.1
        inside = (x > self.x0 + m) & (x < self.x0 + self.nx * self.cell - m) & (z > self.z0 + m) & (z < self.z0 + self.nz * self.cell - m)
        return inside & self.free.ravel()[self.cell_of(x, z)]

    def nearest_cell(self, x: float, z: float) -> int:
        j, i = np.nonzero(self.free)
        d = np.hypot(self.x0 + (i + 0.5) * self.cell - x, self.z0 + (j + 0.5) * self.cell - z)
        k = int(d.argmin())
        return int(j[k] * self.nx + i[k])

    def _all_distances(self, cache: Path) -> np.ndarray:
        """歩けるマスから全マスへの、歩いて行く距離。[出発マス, 行き先マス]"""
        n = self.nx * self.nz
        if cache.exists():
            a = np.load(cache, mmap_mode="r")
            if a.shape == (n, n):
                return np.array(a)
        out = np.full((n, n), FAR, dtype=np.float16)
        src = np.flatnonzero(self.free.ravel())
        fr, c, r2 = self.free, np.float32(self.cell), np.float32(self.cell * 1.4142)
        # 行ごと・列ごとに端から端へ掃いて距離を伝える。変わらなくなるまでくり返す。
        # 斜めは、両わきのマスが空いているときだけ通れる（壁の角をすり抜けない）
        for s in range(0, len(src), 512):
            ss = src[s:s + 512]
            D = np.full((len(ss), self.nz, self.nx), FAR, dtype=np.float32)
            D.reshape(len(ss), -1)[np.arange(len(ss)), ss] = 0
            before = np.inf
            while (total := float(D.sum())) < before - 1e-2:
                before = total
                for M, F in ((D, fr), (D.transpose(0, 2, 1), fr.T)):
                    n_row = F.shape[0]
                    for order in (range(1, n_row), range(n_row - 2, -1, -1)):
                        for j in order:
                            p = j - 1 if order.step == 1 else j + 1
                            ok = F[p] & F[j]
                            cur, prev = M[:, j], M[:, p]
                            best = np.where(ok, np.minimum(cur, prev + c), cur)
                            ok2 = ok[1:] & ok[:-1]
                            best[:, 1:] = np.where(ok2, np.minimum(best[:, 1:], prev[:, :-1] + r2), best[:, 1:])
                            best[:, :-1] = np.where(ok2, np.minimum(best[:, :-1], prev[:, 1:] + r2), best[:, :-1])
                            M[:, j] = best
            out[ss] = D.reshape(len(ss), -1)
        # 壁・家具のマスは、となりの歩けるマスより少し遠いことにする（においの傾きが壁に吸い寄せられないように）
        g = out.reshape(n, self.nz, self.nx)
        blocked = ~fr
        pad = np.pad(g, ((0, 0), (1, 1), (1, 1)), constant_values=FAR)
        near = np.minimum.reduce([pad[:, 1 + dj:1 + dj + self.nz, 1 + di:1 + di + self.nx]
                                  for dj in (-1, 0, 1) for di in (-1, 0, 1)])
        g[:, blocked] = np.minimum(near[:, blocked] + 1.0, FAR)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, out)
        return out

    def smell(self, target_cell: np.ndarray, x: np.ndarray, z: np.ndarray, yaw: np.ndarray):
        """行き先マスの濃さと向き。戻り値は (歩いて行く距離, 体から見た向き。左が正)。"""
        u = (x - self.x0) / self.cell - 0.5
        v = (z - self.z0) / self.cell - 0.5
        i = np.clip(np.floor(u).astype(int), 1, self.nx - 3)
        j = np.clip(np.floor(v).astype(int), 1, self.nz - 3)
        fu, fv = np.clip(u - i, 0, 1), np.clip(v - j, 0, 1)
        c = j * self.nx + i
        d = lambda o: self.dist[target_cell, c + o].astype(np.float32)  # noqa: E731
        d00, d10, d01, d11 = d(0), d(1), d(self.nx), d(self.nx + 1)
        gx = (d10 - d00) * (1 - fv) + (d11 - d01) * fv
        gz = (d01 - d00) * (1 - fu) + (d11 - d10) * fu
        dist = (d00 * (1 - fu) + d10 * fu) * (1 - fv) + (d01 * (1 - fu) + d11 * fu) * fv
        ang = np.arctan2(-gx, -gz) - yaw
        return dist, np.arctan2(np.sin(ang), np.cos(ang))
