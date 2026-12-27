"""別案：意味の場に「自分で組み立てた文は、本物の返事ではない」と見分けさせる。

    python experiments/v5_selfcheck.py        # 約1時間 → results/v5_field.npz, v5_selfcheck.json, 目隠しの表

第4版の続きで分かったこと：意味の場は自分の組み立てた文を人の返事より「合っている」と感じる
（場の合い方 0.42 対 人 0.25）。後押しも選び方も場の感じ方に従うので、場がだまされたままだと
組み立ては良くならない。

ここでは、学習側の会話で脳に実際に文を組み立てさせ、それを「比べる相手」に入れて場を学び直す
（FlowField.learn_fake）。相手の話の形を本当の返事に近づけ、自分の組み立てた文からは離す。
ふだんの学び（ほかの人の返事と比べる）も同時に少しずつ続ける。

測るもの
- 見分け: 調整用の会話で、場が本物の返事を自分の組み立てた文より近いと感じた割合
- 10択: 調整用の会話で、本物の返事を同じ会話のほかの9発言から選べた割合（場が壊れていないかの確認）
- 試験の会話200場面で組み立てた文（v5_blind200.py と同じ場面）を目隠しで判定
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v4_compose import R, run, setup  # noqa: E402


def make_fakes(fb, utts, rows, rng, beta=5.0):
    """各場面で、思い出した返事の中身から1つ文を組み立てる（ふだんの返事と同じやり方）。"""
    from brain.core.mimic import bag
    from experiments.v3_stage1 import ctx
    out = []
    for r in rows:
        c = ctx(utts, r)
        h = fb.think(*c)
        near = (fb.shape @ h).numpy()
        top = np.argpartition(-near, 6)[:6]
        g = bag(fb.b.voc.content(fb.utts[fb.said[rng.choice(top)]]), fb.b.voc.n)
        out.append(np.array(fb.compose(h, g, c[0], rng, beta=beta, goal=float(near.max())), np.int64))
    return out


def tell_apart(fb, fired, fake_fired, rows, ids):
    f = fb.field
    h = f.context(fired, rows)[0]
    y = f.reply(fired, rows[:, 3])[0]
    z = f.reply(fake_fired, ids)[0]
    return float(((h * y).sum(1) > (h * z).sum(1)).float().mean())


def ten_way(fb, fired, rows, dlg, rng):
    """同じ会話のほかの発言9つ（なければ別の会話）と比べて、本物の返事がいちばん近い割合。"""
    f = fb.field
    h = f.context(fired, rows)[0]
    hit = []
    for i, r in enumerate(rows):
        same = np.where(dlg == dlg[r[3]])[0]
        same = same[same != r[3]]
        neg = rng.choice(same, 9, replace=len(same) < 9)
        y = f.reply(fired, np.concatenate([[r[3]], neg]))[0]
        hit.append(int((y @ h[i]).argmax()) == 0)
    return float(np.mean(hit))


def main(n_fake=16000, lr=0.02, epochs=2, batch=512):
    """lr, epochs: 見分けの学びの強さ。コマンドラインで  --lr 0.05 --epochs 8  のように変えられる。"""
    from brain.core.longspeak import SeqSpeaker
    from experiments.v3_stage1 import load_corpus
    from experiments.v4_train import split
    t0 = time.time()
    fb, utts, Va, T, seen, V = setup()
    _, _, dlg, test = load_corpus()
    P = split(utts, dlg, test)[0]
    fb.b.speak = SeqSpeaker.load(fb.b.speak, fb.cells, R / "v5_speak.npz")
    rng = np.random.default_rng(0)
    tr = P[rng.choice(len(P), n_fake, replace=False)]
    va = Va[rng.choice(len(Va), 1000, replace=False)]
    cache = Path("/tmp/v5_fakes.npz")           # 組み立てに25分ほどかかるので、作った文はとっておく
    if cache.exists():
        z = np.load(cache)
        cut = lambda flat, lens: [a for a in np.split(flat, np.cumsum(lens)[:-1])]  # noqa: E731
        fakes, vfakes = cut(z["f"], z["fl"]), cut(z["v"], z["vl"])
    else:
        fakes = make_fakes(fb, utts, tr, rng)
        vfakes = make_fakes(fb, utts, va, rng)
        np.savez(cache, f=np.concatenate(fakes), fl=[len(x) for x in fakes],
                 v=np.concatenate(vfakes), vl=[len(x) for x in vfakes])
    print(f"組み立てた文 {len(fakes)}+{len(vfakes)}（{time.time() - t0:.0f}秒）", flush=True)
    fired = fb.cells.hear(utts)
    ff = fb.cells.hear(fakes)
    vf = fb.cells.hear(vfakes)
    ok = np.array([len(s) > 0 for s in fakes])
    res = {"前": {"見分け": tell_apart(fb, fired, vf, va, np.arange(len(va))),
                 "10択": ten_way(fb, fired, va, dlg, np.random.default_rng(1))}}
    print("前", res["前"], flush=True)
    f = fb.field
    for _ in range(100):                      # シナプスの使われ具合（メタ可塑性）を思い出す。重みは変えない
        rows = P[rng.choice(len(P), 1024)]
        f.learn(fired, rows, 0.0, 0.3, rng, dlg[rows[:, 3]])
    idx = np.where(ok)[0]
    for ep in range(epochs):
        ls = []
        for s in range(0, len(idx) - batch, batch):
            k = idx[rng.permutation(len(idx))[:batch]]
            ls.append(f.learn_fake(fired, tr[k], ff, k, lr, 0.3, rng))
            rows = P[rng.choice(len(P), 1024)]
            f.learn(fired, rows, lr, 0.3, rng, dlg[rows[:, 3]])
        print(f"  見分けの学び {ep + 1}周目 ずれ {np.mean(ls):.3f}", flush=True)
    res["後"] = {"見分け": tell_apart(fb, fired, vf, va, np.arange(len(va))),
                "10択": ten_way(fb, fired, va, dlg, np.random.default_rng(1))}
    print("後", res["後"], flush=True)
    np.savez(R / "v5_field.npz", seed=f.seed, **f.state())
    fb.remember(utts, P[:, 3], fired=fired)
    rows = T[np.random.default_rng(31).choice(len(T), 200, replace=False)]
    out = run(fb, utts, rows, seen, V, {"第5版・見分けあり": ("gen", 5.0), "ふつうの返事（見分けあり）": ("mix", 5.0)})
    res.update({k: {a: b for a, b in v.items()} for k, v in out.items()})
    (R / "v5_selfcheck.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # 目隠しの表：見分けありの組み立て・見分けなしの組み立て（v5_blind200 と同じ文）・でたらめ
    old_t = (R / "v5_blind200.tsv").read_text(encoding="utf-8").split("\n")[1:]
    old_k = [x.split("\t") for x in (R / "v5_blind200_key.tsv").read_text(encoding="utf-8").split("\n")[1:]]
    old = {}
    for t, (_, sc, src) in zip(old_t, old_k):
        old[(int(sc), src)] = t.split("\t")
    g = np.random.default_rng(33)
    table, key, k = ["番号\t前の自分の発言\t相手の発言\t返事"], ["番号\t場面\t出どころ"], 0
    for i in range(len(rows)):
        m, h = old[(i, "第5版")][1:3]
        opts = [("見分けあり", out["第5版・見分けあり"]["返事"][i]), ("第5版", old[(i, "第5版")][3]),
                ("でたらめ", old[(i, "でたらめ")][3])]
        for j in g.permutation(3):
            table.append(f"{k}\t{m}\t{h}\t{opts[j][1]}")
            key.append(f"{k}\t{i}\t{opts[j][0]}")
            k += 1
    (R / "v5_selfcheck_blind.tsv").write_text("\n".join(table), encoding="utf-8")
    (R / "v5_selfcheck_blind_key.tsv").write_text("\n".join(key), encoding="utf-8")
    print(f"おわり（{time.time() - t0:.0f}秒）")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    main(lr=a.lr, epochs=a.epochs)
