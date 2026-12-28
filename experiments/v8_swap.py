"""主語と目的語を入れ替えても、脳は同じ返事を選ぶか（文の構造を見ているかの試験）。

    python experiments/v8_swap.py

試験の会話で、相手の文に「〇〇が／は／を／に／と」が2つあれば、その〇〇どうしを入れ替える
（例：「犬が猫を追いかけた」→「猫が犬を追いかけた」）。語の集まりは同じで、意味だけが変わる。
語の集まりしか見ない脳なら、入れ替えても本当の返事への点はまったく変わらない。
構造を見ている脳なら、意味が変わったぶん本当の返事への点が下がるはず。

比べるのは 第4版の意味の場（語・語順・結びつき）と、同じ学び方で語だけを見る意味の場。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
PARTICLES = ("が", "は", "を", "に", "と")


def swap(u, words, part, n_func):
    """入れ替えられる2語を探して入れ替えた文を返す（なければ None）。"""
    pos = [i for i in range(len(u) - 1) if u[i] >= n_func and u[i + 1] in part]
    for a in range(len(pos)):
        for b in range(a + 1, len(pos)):
            i, j = pos[a], pos[b]
            if u[i] != u[j]:
                v = u.copy()
                v[i], v[j] = u[j], u[i]
                return v
    return None


def words_only(fired, V):
    ptr, K = fired
    keep = K < V
    own = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))[keep]
    return np.concatenate([[0], np.cumsum(np.bincount(own, minlength=len(ptr) - 1))]), K[keep]


def main():
    from brain.core.flow import FlowField
    from experiments.v4_train import train
    from experiments.v7_more_data import build
    utts, dlg, P, _, va, te, cells, fired, info, z = build("")
    from experiments.v3_stage1 import load_corpus
    words = load_corpus()[0]
    idx = {w: i for i, w in enumerate(words)}
    part = {idx[p] for p in PARTICLES if p in idx}
    rng = np.random.default_rng(11)
    T = np.concatenate([te, va])  # 場面を多めに：試験＋調整用
    rows, new = [], []
    for r in T:
        v = swap(np.asarray(utts[r[0]]), words, part, cells.n_func)
        if v is not None:
            rows.append(r)
            new.append(v)
    rows = np.array(rows)
    print("入れ替えられた場面", len(rows), flush=True)
    n0 = len(utts)
    utts2 = list(utts) + new
    rows_sw = rows.copy()
    rows_sw[:, 0] = n0 + np.arange(len(rows))
    cand = []
    for r in rows:
        same = np.where(dlg == dlg[r[3]])[0]
        same = same[(same != r[3]) & (same != r[0])]
        cand.append(np.concatenate([[r[3]], rng.choice(same, 9, replace=len(same) < 9)]))
    f_all = cells.hear(utts2)
    f_w = words_only(f_all, cells.V)
    full = FlowField(cells.n, seed=int(z["seed"]))
    full.load_state(z)
    wf = FlowField(cells.n, seed=0)
    train(wf, words_only(fired, cells.V), P, dlg)
    out = {"場面": len(rows), "例": [" ".join(words[i] for i in utts[rows[k, 0]]) + " → " +
                                   " ".join(words[i] for i in new[k]) for k in range(5)]}
    for name, f, cf in (("語・語順・結びつき（第4版）", full, f_all), ("語だけ", wf, f_w)):
        h0 = f.context(cf, rows)[0]
        h1 = f.context(cf, rows_sw)[0]
        acc0, acc1, d_true, d_gap = [], [], [], []
        for i, ids in enumerate(cand):
            y = f.reply(cf, ids)[0]
            s0, s1 = (y @ h0[i]).numpy(), (y @ h1[i]).numpy()
            acc0.append(s0.argmax() == 0)
            acc1.append(s1.argmax() == 0)
            d_true.append(s1[0] - s0[0])
            d_gap.append((s1[0] - s1[1:].max()) - (s0[0] - s0[1:].max()))
        out[name] = {"10択（元の文）": float(np.mean(acc0)), "10択（入れ替えた文）": float(np.mean(acc1)),
                     "本当の返事への点の変化": float(np.mean(d_true)),
                     "本当の返事が点を下げた割合": float(np.mean(np.array(d_gap) < 0)),
                     "文の形の変わり方（1−コサイン）": float(1 - (h0 * h1).sum(1).mean())}
        print(name, out[name], flush=True)
    (R / "v8_swap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
