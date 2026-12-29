"""言いかけの記憶を持つ話す野（brain/core/longspeak.py）を学ばせ、試験の会話で比べる。

    python experiments/v5_speak.py --compare     # 3つの話す野を同じ教材の1/3で学ばせて比べる（約1時間）
    python experiments/v5_speak.py               # 言いかけの記憶ありを教材すべてで学ぶ → results/v5_speak.npz

比べる話す野
- いまの話す野     : 直前の2語＋中身（第4版と同じ、細胞7,000）
- 細胞を増やしただけ: 3つ目の混ぜる層が直前の2語と中身だけを受ける（細胞10,000）
- 言いかけの記憶あり: 3つ目の混ぜる層が直前の3語・3語より前に言った中身・最後の中身の語も受ける（細胞10,000）

ものさし（試験の会話の、人が実際に言った文）
- 次の語の当てにくさ（1語あたりの -log 確率。小さいほどよい）
- 次の語の1位がそのまま当たった割合
- 文の4語目より後ろだけで見た同じ2つ（2語より前の流れが効くのはここ）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.longspeak import LongSpeaker, SeqSpeaker, said_inputs  # noqa: E402
from brain.core.mimic import BOS, EOS, MimicBrain, Vocab, bag  # noqa: E402
from experiments.v3_stage1 import load_corpus, pairs  # noqa: E402
from experiments.v4_speak import GROUP, fire, learn, out, pack  # noqa: E402

VA = np.array([1.0, 0.6], np.float32)


def rows(sp, sent, gi, gw, hi, hv):
    """1文ぶんの、各混ぜる層への入力の並び。"""
    V = sp.V
    ti, tv = np.concatenate([2 * V + gi, 3 * V + hi]), np.concatenate([gw, hv]).astype(np.float32)
    seq = np.concatenate([[BOS, BOS], sent[:40], [EOS]])
    La, Lb, Lc = [], [], []
    Lx = sp.extra(seq[:-1]) if hasattr(sp, "extra") else None
    for t in range(2, len(seq)):
        ia = np.array([seq[t - 1], V + seq[t - 2]])
        La.append((ia, VA))
        Lb.append((np.concatenate([ia, ti]), np.concatenate([VA, tv])))
        if getattr(sp, "mix_c", None):
            Lc.append(said_inputs(seq[:t], V, sp.voc.n_func, gi, gw, sp.long))
    return La, Lb, Lc, Lx, seq[2:]


def code(sp, La, Lb, Lc, Lx):
    """Lc は3つ目の混ぜる層への入力、Lx は出口へ直接届く細胞（語順・結びつき）。"""
    mixes = [(sp.mix_a, La), (sp.mix_b, Lb)] + ([(sp.mix_c, Lc)] if getattr(sp, "mix_c", None) else [])
    I, R, off = [], [], 0
    for mx, L in mixes:
        A, Ra = fire(*pack(L), mx.post, mx.w, mx.n_h, mx.k)
        I.append(np.where(A >= 0, A + off, -1))
        R.append(Ra)
        off += mx.n_h
    if hasattr(sp, "extra"):
        k = max(1, max(len(i) for i, _ in Lx))
        X, RX = np.full((len(Lx), k), -1, np.int32), np.zeros((len(Lx), k), np.float32)
        for r, (i, v) in enumerate(Lx):
            X[r, :len(i)], RX[r, :len(i)] = i + off, v
        I.append(X)
        R.append(RX)
    I, R = np.concatenate(I, 1), np.concatenate(R, 1)
    m = I >= 0
    return np.concatenate([[0], np.cumsum(m.sum(1))]), I[m], R[m]


def train(sp, utts, P, rng, lr=1.5, batch=1024, limit=None, name="", boost=256.0):
    """boost: 出口へ直接つながる細胞（語順・結びつき）の学ぶ速さの倍率。
    混ぜる層の細胞はいろいろな場面で発火して少しずつ学ぶが、語順の細胞は特定の並びでしか
    発火しないので、同じ学ぶ速さでは教材を1周しても重みがほとんど育たない。"""
    V = sp.V
    WG = np.zeros((V // GROUP, sp.n_h, GROUP), np.float32)
    bias = np.zeros(V, np.float32)
    t0, La, Lb, Lc, Lx, ys, ls = time.time(), [], [], [], [], [], []
    order = rng.permutation(len(P))[:limit]
    for j, k in enumerate(order):
        r = P[k]
        sent = utts[r[3]]
        c = sp.voc.content(sent)
        gi, gw = bag(c[rng.random(len(c)) > 0.25], V)    # 中身の一部が抜けても言えるように
        hi, hv = bag(utts[r[0]], V, 0.5)
        a, b, cc, x, y = rows(sp, sent, gi, gw, hi, hv)
        La += a
        Lb += b
        Lc += cc
        Lx += x or []
        ys.extend(y)
        if len(ys) < batch and j < len(order) - 1:
            continue
        ptr, I, R = code(sp, La, Lb, Lc, Lx)
        n, y = len(ys), np.array(ys)
        p = out(ptr, I, R, WG, bias)
        ls.append(float(-np.log(p[np.arange(n), y] + 1e-9).mean()))
        err = -p
        err[np.arange(n), y] += 1
        RL = R * np.where(I >= sp.n_base, np.float32(boost), np.float32(1)) if hasattr(sp, "extra") else R
        learn(ptr, I, RL, err, WG, np.float32(lr / n))
        bias += err.sum(0) * (0.1 * lr / n)
        La, Lb, Lc, Lx, ys = [], [], [], [], []
        if len(ls) % 200 == 1:
            print(f"  {name} {j:>7}/{len(order)} ずれ {np.mean(ls[-50:]):.3f}（{time.time() - t0:.0f}秒）", flush=True)
    sp.read.W[:] = WG.transpose(1, 0, 2).reshape(sp.n_h, V)
    sp.read.b[:] = bias
    return sp


def evaluate(sp, utts, P, n=3000, seed=7):
    """試験の会話の人の文を1語ずつ読み、次の語をどれだけ当てられるか。"""
    rng = np.random.default_rng(seed)
    V = sp.V
    WG = np.ascontiguousarray(sp.read.W.reshape(sp.n_h, V // GROUP, GROUP).transpose(1, 0, 2))
    nll, hit, pos = [], [], []
    for k in rng.choice(len(P), n, replace=False):
        r = P[k]
        sent = utts[r[3]]
        gi, gw = bag(sp.voc.content(sent), V)
        hi, hv = bag(utts[r[0]], V, 0.5)
        a, b, c, x, y = rows(sp, sent, gi, gw, hi, hv)
        ptr, I, R = code(sp, a, b, c, x)
        p = out(ptr, I, R, WG, sp.read.b)
        py = p[np.arange(len(y)), y]
        nll.extend(-np.log(py + 1e-9))
        hit.extend(p.argmax(1) == y)
        pos.extend(np.arange(len(y)))
    nll, hit, pos = map(np.array, (nll, hit, pos))
    late = pos >= 3
    return {"当てにくさ": float(nll.mean()), "1位が当たる": float(hit.mean()),
            "4語目以降の当てにくさ": float(nll[late].mean()), "4語目以降の1位": float(hit[late].mean()),
            "語の数": int(len(nll))}


def flow_cells(V):
    from brain.core.flow import FlowCells
    cells = FlowCells(V)
    cells.load_state(np.load(ROOT / "results" / "v4_flow.npz"))
    return cells


def make(kind, voc, seed=0):
    base = MimicBrain(voc, seed).speak           # 混ぜる層のつながりは第3版の脳と同じ seed
    if kind == "いまの話す野":
        return base
    if kind.startswith("語順の細胞"):
        return SeqSpeaker(base, flow_cells(voc.n), bind="結びつき" in kind, n_c=3000 if "細胞を増やす" in kind else 0)
    return LongSpeaker(base, long=(kind == "言いかけの記憶あり"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--limit", type=int, default=130000)
    ap.add_argument("--kinds", default="いまの話す野,細胞を増やしただけ,言いかけの記憶あり")
    ap.add_argument("--full", default="語順の細胞＋結びつき")
    a = ap.parse_args()
    words, utts, dlg, test = load_corpus()
    voc = Vocab(words)
    P = pairs(utts, dlg, ~test)
    T = pairs(utts, dlg, test)
    if a.compare:
        path = ROOT / "results" / "v5_speak_compare.json"
        res = json.loads(path.read_text()) if path.exists() else {}
        for kind in a.kinds.split(","):
            sp = train(make(kind, voc), utts, P, np.random.default_rng(0), limit=a.limit, name=kind)
            res[kind] = evaluate(sp, utts, T)
            print(kind, res[kind], flush=True)
            del sp
            path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        return
    sp = train(make(a.full, voc), utts, P, np.random.default_rng(0), name="全教材")
    sp.save(ROOT / "results" / "v5_speak.npz")
    r = evaluate(sp, utts, T)
    print(r)
    (ROOT / "results" / "v5_speak_full.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
