"""PCI（摂動複雑性指数）を真似た「意識レベル計」。

人間の PCI（Casali ほか 2013）は、脳を TMS で一度だけ刺激し、返ってきた反応が
「どれだけ広く」「どれだけ複雑に（同じ形の繰り返しでなく）」広がるかを、
反応のパターンの圧縮しにくさ（Lempel-Ziv 複雑度）で測る。覚醒中は高く、
深い睡眠や麻酔では反応が局所的か一様になって低くなる。

シミュレーションなので、人間ではできない比べ方ができる。
  回路をまるごと複製し、同じゆらぎ（同じ乱数）で
    A：ある概念の皮質集団に短い電流パルスを入れる
    B：何もしない
  を並べて動かす。A と B の差が「その刺激が引き起こした反応」そのもの。
  差を概念×時間の 0/1 の表にして、Lempel-Ziv 複雑度で数える。
"""

from __future__ import annotations

import copy

import numpy as np


def lz76(s) -> int:
    """Lempel-Ziv（1976）複雑度。列の中に「新しい部分列」が何回現れたかを数える。

    0/1 の列でも、概念番号の列のような多種類の記号の列でも使える。
    """
    s = list(s)
    n = len(s)
    if n == 0:
        return 0
    c, i, k, l, k_max = 1, 0, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            k_max = max(k, k_max)
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


def pci_of(mat: np.ndarray) -> float:
    """0/1 の表（行=チャンネル, 列=時間）から PCI を出す。Casali ほか 2013 と同じ正規化。"""
    flat = mat.T.reshape(-1).astype(np.int8)  # 時間ごとに全チャンネルを並べる
    L = flat.size
    p = flat.mean()
    if p == 0 or p == 1:
        return 0.0
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return float(lz76(flat) * np.log2(L) / (L * h))


def _counts(th, sc, sg, bc, bg) -> None:
    bc += np.bincount(th.of_c[sc], minlength=th.m)
    bg += np.bincount(th.of_g[sg], minlength=th.m)


def perturb_once(th, target: int, rng: np.random.Generator, *, pulse_mv: float = 30.0,
                 pulse_ms: int = 10, after_ms: int = 300, bin_ms: int = 5, min_diff: int = 2,
                 ext_fn=None) -> dict:
    """th を複製して刺激あり／なしを同じゆらぎで動かし、差の 0/1 表を返す。th 自体は進めない。"""
    a = copy.deepcopy(th)
    b = copy.deepcopy(th)
    seed = int(rng.integers(1 << 31))
    a.rng = a.C.rng = a.G.rng = np.random.default_rng(seed)
    b.rng = b.C.rng = b.G.rng = np.random.default_rng(seed)
    pulse = np.zeros(th.nc, dtype=np.float32)
    pulse[th.of_c == target] = pulse_mv
    n_bin = after_ms // bin_ms
    da = np.zeros((2 * th.m, n_bin), dtype=np.int32)
    db = np.zeros_like(da)
    for t in range(after_ms):
        ext = ext_fn(t) if ext_fn else 0.0
        sa = a.step(ext + (pulse if t < pulse_ms else 0.0))
        sb = b.step(ext)
        k = t // bin_ms
        _counts(th, *sa, da[:th.m, k], da[th.m:, k])
        _counts(th, *sb, db[:th.m, k], db[th.m:, k])
    diff = np.abs(da - db) >= min_diff
    diff_c = diff[:th.m]
    return {
        "pci": pci_of(diff),
        "spread": int(diff_c.any(axis=1).sum()),          # 反応が届いた皮質の概念の数
        "duration_ms": int((np.where(diff.any(axis=0))[0].max() + 1) * bin_ms) if diff.any() else 0,
        "active_fraction": float(diff.mean()),
    }


def measure(th, n_trials: int, rng: np.random.Generator, gap_ms: int = 500, ext_fn=None, **kw) -> dict:
    """回路を自由に動かしながら、gap_ms ごとにランダムな概念を刺激して平均をとる。"""
    rows = []
    for _ in range(n_trials):
        for _t in range(gap_ms):
            th.step(ext_fn(0) if ext_fn else 0.0)
        rows.append(perturb_once(th, int(rng.integers(th.m)), rng, ext_fn=ext_fn, **kw))
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["pci_sd"] = float(np.std([r["pci"] for r in rows]))
    out["trials"] = rows
    return out


def diversity(winner: np.ndarray, n_symbols: int) -> float:
    """自発的な考えの流れの多様さ（2軸目）。

    PCI は「刺激が全体に広がるか（統合）」を見るが、1つの考えに固まった回路でも
    刺激で別の固まり方に移れば高く出てしまう。そこで、刺激を与えずに動かしたときの
    「舞台にいる概念の列」（20msごと、燃えていなければ空き記号）の Lempel-Ziv
    複雑度も測る。考えが固まっていれば0に近く、でたらめに飛べば1に近い。
    自発活動の LZ 複雑度は、麻酔で意識が落ちると下がることが人間でも知られている
    （Schartner ほか 2015）。

    正規化は c · log_k(n) / n（k は記号の種類 = 概念数 + 空き）。
    """
    seq = np.where(winner >= 0, winner, n_symbols).astype(int)
    n = len(seq)
    if n < 2:
        return 0.0
    return float(lz76(seq) * np.log(n) / np.log(n_symbols + 1) / n)
