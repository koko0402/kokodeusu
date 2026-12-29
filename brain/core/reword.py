"""思い出した人の文を、いまの相手の言葉に合わせて言い換える。

文を一から組み立てると、話題の言葉は合っていても話がかみ合わなかった（第4版・第5版）。
一方、思い出した人の文は約4割かみ合う。そこで思い出した文を土台にして、一部の言葉だけを入れ替える。

入れ替えの決め方（人が書いた規則や言い換え表はない）
- 相手が言った中身の語は、聞いたあとしばらく頭に残っている（プライミング）。入れ替えの候補はこの語だけ。
- 思い出した文の中身の語ひとつひとつについて、話す野に「この位置にこの語を言ってもよいか」を聞く。
  比べるのは、その位置での候補語と元の語の出やすさ、そして次の語が候補語のあとでも元の語のあとと同じくらい
  出やすいか。両方を足して元の語より自然なら入れ替える。
- 入れ替えたあと、耳（Listener）で文全体を聞き、不自然なら元に戻す。
- 入れ替えてよいのは「同じ並びの中で聞くことが多い語」どうしだけ（kin）。どの語の前後にどんな語が来たかを
  聞いた経験から、語ごとに前後の感じを持ち、それが似ている語を仲間と感じる（犬と猫、車とバイク）。
  品詞の表は使わないが、「楽器→難しい」のような、並びでの役目が違う入れ替えはこれで起きなくなる。
意味の場（返事の良し悪しを感じる側）は入れ替えの判断に使わない。場は相手の言葉が入った文を
いつも高く感じるので、場で決めると点数だけ上がって中身が崩れるから（第4版の続きで分かったこと）。
"""
from __future__ import annotations

import numpy as np

from .mimic import BOS, bag


def kin_sense(utts, V, keep=None, K=600):
    """語ごとの「前後の感じ」。すぐ右・すぐ左に来た語（よく出る K 語）の回数を数え、対数をとって長さをそろえる。
    keep: 数えてよい発言かどうか（試験の会話は数えない）。"""
    L = np.zeros((V, K), np.float32)
    Rr = np.zeros((V, K), np.float32)
    for i, u in enumerate(utts):
        if (keep is not None and not keep[i]) or len(u) < 2:
            continue
        a, b = u[:-1], u[1:]
        m = b < K
        np.add.at(L, (a[m], b[m]), 1)
        m = a < K
        np.add.at(Rr, (b[m], a[m]), 1)
    X = np.log1p(np.concatenate([L, Rr], 1))
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)


def _lp(sp, said, gi, gw, heard):
    return np.log(sp.read.out1(*sp.hs(said, gi, gw, heard)) + 1e-9)


def reword(brain, sent, heard, kin, max_swap=2, margin=0.0, near=0.75, use_ear=True):
    """思い出した文 sent を相手の発言 heard に合わせて言い換える。戻り値は (新しい文, 入れ替えた数)。"""
    voc, sp = brain.voc, brain.speak
    sent = [int(w) for w in sent]
    heard = np.asarray(heard, np.int64)
    primed = [int(w) for w in voc.content(heard) if w not in sent]
    if not primed or not sent:
        return np.array(sent, np.int64), 0
    body = voc.content(np.array(sent))
    out, n = list(sent), 0
    for j in range(len(out)):
        if n >= max_swap or out[j] < voc.n_func or out[j] in heard:
            continue
        pre = [BOS, BOS] + out[:j]
        # 言いたい中身は元の文のまま。ただし入れ替えを考える語そのものは外す（元の語だけがひいきされないように）
        gi, gw = bag(body[body != out[j]].astype(np.int64), voc.n)
        lp = _lp(sp, pre, gi, gw, heard)
        nxt = out[j + 1] if j + 1 < len(out) else None
        base = lp[out[j]]
        if nxt is not None:
            base += _lp(sp, pre + [out[j]], gi, gw, heard)[nxt]
        best, best_w = base + margin, None
        for w in primed:
            if w in out or float(kin[w] @ kin[out[j]]) < near:
                continue
            s = lp[w]
            if nxt is not None:
                s += _lp(sp, pre + [w], gi, gw, heard)[nxt]
            if s > best:
                best, best_w = s, w
        if best_w is not None:
            trial = out[:j] + [best_w] + out[j + 1:]
            ear = brain.ear
            if use_ear and ear is not None and ear.judge(np.array(trial)) < brain.floor_for(trial):
                continue
            out, n = trial, n + 1
    return np.array(out, np.int64), n
