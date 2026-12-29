"""残響の層は何語前まで覚えているか：時間を刻む LIF の層と、時間を刻まない層（v8 の残響の層）を比べる。

    python experiments/v9_memory_capacity.py      # → results/v9_memory_capacity.json

別のAIから「v8 の残響の層が効かなかったのは、時間を刻まない計算だから」という意見をもらったので確かめる。
実際の雑談の文を1語ずつ聞かせ、いまの層の活動だけから「d 語前に聞いた語」を当てる（線形の読み出し）。
当てるのはよく出る200語。d=0 はいま聞いた語。
  - 時間を刻まない層：brain/core/reservoir.py（各瞬間に上位 k 個が発火, もれ0.6）
  - 時間を刻む LIF の層：1ミリ秒刻み、1語20ミリ秒。細胞どうしは疎にランダムにつながる。
    つながりの強さは「スペクトル半径」ρ で決める（他のAIのおすすめは0.9〜0.99）。
どちらも細胞2,000個。つながりを切った層（ρ=0、つながりの強さ0）も比べる。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
N, TOP, LAGS = 2000, 200, (0, 1, 2, 3, 4)


def lif_states(seqs, rho, seed=0, ms=20, fan=20):
    rng = np.random.default_rng(seed)
    tgt = rng.integers(0, N, (N, fan))            # 細胞 a から tgt[a] へ
    wt = rng.normal(0, 1, (N, fan))
    D = np.zeros((N, N))
    np.add.at(D, (np.repeat(np.arange(N), fan), tgt.ravel()), wt.ravel())
    lam = np.abs(np.linalg.eigvals(D)).max()
    wt = wt * (rho / lam)
    w_in = rng.random((TOP + 1, N)) < 0.05
    out = []
    for seq in seqs:
        v = np.zeros(N)
        i = np.zeros(N)
        ref = np.zeros(N)
        rate = np.zeros(N)            # 発火のなごり（時定数20ms）。読み出しはこれを見る
        st = []
        for w in seq:
            drive = 20.0 * w_in[w]
            cnt = np.zeros(N)
            for _ in range(ms):
                s = v >= 15.0
                v[s] = 0.0
                ref[s] = 2.0
                cnt += s
                rate = rate * np.exp(-1 / 20) + s
                i = i * np.exp(-1 / 5)
                if s.any():
                    np.add.at(i, tgt[s].ravel(), 12.0 * wt[s].ravel())
                v = np.where(ref > 0, 0.0, v + (-v + i + drive) / 10.0)
                ref = np.maximum(ref - 1, 0)
            st.append(rate.copy())
        out.append(np.array(st))
    return out


def discrete_states(seqs, g, k=24):
    from brain.core.reservoir import Reservoir
    r = Reservoir(TOP + 1, N=N, k=k, g_rec=g)
    ptr, K = r.hear([np.asarray(s) for s in seqs])
    out = []
    for n, s in enumerate(seqs):
        ks = K[ptr[n]:ptr[n + 1]].reshape(len(s), k)
        x = np.zeros((len(s), N))
        for t in range(len(s)):
            x[t, ks[t]] = 1.0
        out.append(x)
    return out


def decode(states, seqs):
    """d 語前の語を、いまの活動から線形に当てる（リッジ回帰, 前7割で学び後3割で試す）。"""
    res = {}
    n_tr = int(len(seqs) * 0.7)
    for d in LAGS:
        X, Y, part = [], [], []
        for k, (x, s) in enumerate(zip(states, seqs)):
            for t in range(d, len(s)):
                if s[t - d] < TOP:
                    X.append(x[t])
                    Y.append(s[t - d])
                    part.append(k < n_tr)
        X, Y, part = np.array(X), np.array(Y), np.array(part)
        X = np.hstack([X, np.ones((len(X), 1))])
        T = np.eye(TOP)[Y]
        A = X[part]
        Wout = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ T[part])
        res[d] = float(((X[~part] @ Wout).argmax(1) == Y[~part]).mean())
    return res


def main():
    from experiments.v3_stage1 import load_corpus
    words, utts, dlg, test = load_corpus()
    rng = np.random.default_rng(0)
    pick = rng.choice(np.where(~test[dlg])[0], 1500, replace=False)
    seqs = []
    for i in pick:
        u = np.asarray(utts[i])
        u = u[u > 3]
        if 4 <= len(u) <= 25:
            seqs.append(np.where(u < TOP + 4, u - 4, TOP))
    print("文", len(seqs), "語", sum(len(s) for s in seqs), flush=True)
    out = {"よく出る200語のでたらめ": 1 / TOP}
    for g in (0.0, 0.8):
        out[f"時間を刻まない層 g={g}"] = decode(discrete_states(seqs, g), seqs)
        print(list(out.items())[-1], flush=True)
    for rho in (0.0, 0.95, 2.0):
        out[f"時間を刻むLIFの層 ρ={rho}"] = decode(lif_states(seqs, rho), seqs)
        print(list(out.items())[-1], flush=True)
    (ROOT / "results" / "v9_memory_capacity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                              encoding="utf-8")


if __name__ == "__main__":
    main()
