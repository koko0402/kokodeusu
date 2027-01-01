"""話題（トピック）単位で考えの流れを測る道具。

R1 の「次の考えが経験どおり 79〜85%」は、20ms ごとの「いちばん強い概念」の入れ替わりで
数えていた。ところが舞台では関係する概念が 3〜7 個まとめて燃えていて、その入れ替わりの
98〜99% は「すでに一緒に燃えていた概念どうしの順位の交代」だった（保存データで再確認）。
これは話題が変わったのではなく、同じ話題の中で最大値が入れ替わっただけ。

そこで、独り言（monologue.py）と同じ決め方で「話題」を切り出し、話題から話題への
移り変わりを数える。比べる相手（帰無仮説）も2つ用意する。
  ・無作為な時刻：次の話題の新しい概念を、同じ実行の中の無作為に選んだ別の話題と比べる
    （「この脳の話題はどれも似たような概念ばかり」という効果を差し引くため）
  ・無作為な概念：新しい概念を、出現回数をそろえた無作為な概念に置きかえる
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Topic:
    start: int          # 窓の番号（window ミリ秒ごと）
    end: int
    members: frozenset  # 話題に含まれる概念
    order: tuple        # 燃え始めた順


def segment(g_hz: np.ndarray, hz_on: float = 40.0, win: int = 5, stable: int = 2,
            jac: float = 0.5) -> list[Topic]:
    """舞台の発火率（窓×概念）を話題の列にする。

    win 個の窓（既定 20ms×5 = 100ms）ごとにまとめて、40Hz 以上の概念の集まりを見る。
    集まりがひとつ前とジャッカード係数 jac 以上で重なるあいだは同じ話題。
    stable 個（200ms）以上続いたものだけを話題として数える。
    """
    n = g_hz.shape[0] // win
    hz = g_hz[: n * win].reshape(n, win, -1).mean(axis=1)
    on = hz >= hz_on
    topics: list[Topic] = []
    cur: set[int] = set()
    start = 0
    onset: dict[int, int] = {}
    members: set[int] = set()

    def close(t_end: int) -> None:
        if cur and t_end - start >= stable:
            order = tuple(sorted(members, key=lambda c: onset.get(c, t_end)))
            topics.append(Topic(start, t_end, frozenset(members), order))

    for t in range(n):
        now = set(np.flatnonzero(on[t]).tolist())
        j = len(now & cur) / max(len(now | cur), 1)
        if now and cur and j >= jac:
            for c in now - members:
                onset[c] = t
            members |= now
            cur = now
            continue
        close(t)
        cur, start = now, t
        members = set(now)
        onset = {c: t for c in now}
    close(n)
    return topics


def cooccur(episodes: list[list[str]], index: dict[str, int], m: int) -> np.ndarray:
    co = np.zeros((m, m), dtype=bool)
    for e in episodes:
        ids = [index[w] for w in e if w in index]
        for i in ids:
            co[i, ids] = True
    np.fill_diagonal(co, False)
    return co


def topic_metrics(topics: list[Topic], co: np.ndarray, episodes_ids: list[set[int]] | None = None,
                  seed: int = 0, minutes: float | None = None) -> dict:
    """話題単位の指標をまとめて返す。"""
    rng = np.random.default_rng(seed)
    m = co.shape[0]
    res: dict = {"topics": len(topics)}
    if minutes:
        res["topics_per_min"] = len(topics) / minutes
    if len(topics) < 3:
        return res
    sizes = [len(t.members) for t in topics]
    res["topic_size"] = float(np.mean(sizes))
    res["topic_ms"] = float(np.mean([(t.end - t.start) for t in topics]) * 100)

    def related(new: set[int], prev: frozenset) -> float:
        return float(np.mean([any(co[c, p] for p in prev) for c in new]))

    def graded(new: set[int], prev: frozenset) -> float:
        # 新しい概念1つにつき、前の話題の概念のうち一緒に経験したものの割合（0〜1）
        pv = list(prev)
        return float(np.mean([co[c, pv].mean() for c in new]))

    real, rt, rc, g_real, g_rt = [], [], [], [], []
    counts = np.zeros(m)
    for t in topics:
        for c in t.members:
            counts[c] += 1
    p_conc = counts / counts.sum()
    for a, b in zip(topics, topics[1:]):
        new = set(b.members - a.members)
        if not new:
            continue
        real.append(related(new, a.members))
        # 比べる相手は、新しい概念を1つも含まない別の時刻の話題（同じ話題そのものを引かないため）
        pool = [t for t in topics if t is not a and t is not b and not (t.members & new)]
        other = pool[rng.integers(len(pool))] if pool else topics[rng.integers(len(topics))]
        rt.append(related(new, other.members))
        g_real.append(graded(new, a.members))
        g_rt.append(graded(new, other.members))
        fake = set(rng.choice(m, size=len(new), replace=False, p=p_conc).tolist()) if (p_conc > 0).sum() >= len(new) else new
        rc.append(related(fake, a.members))
    res["follow_topic"] = float(np.mean(real)) if real else 0.0
    res["null_random_time"] = float(np.mean(rt)) if rt else 0.0
    res["null_random_concept"] = float(np.mean(rc)) if rc else 0.0
    res["follow_minus_null"] = res["follow_topic"] - res["null_random_time"]
    res["graded_follow"] = float(np.mean(g_real)) if g_real else 0.0
    res["graded_null_time"] = float(np.mean(g_rt)) if g_rt else 0.0
    # 同じ話題への逆戻り（直前5話題のどれかとジャッカード 0.5 以上）
    rep = []
    for i, t in enumerate(topics):
        prev = topics[max(0, i - 5): i]
        rep.append(any(len(t.members & p.members) / len(t.members | p.members) >= 0.5 for p in prev))
    res["repeat_rate"] = float(np.mean(rep))
    # 話題に出た概念の種類とかたより（エントロピー、ビット）
    res["unique_concepts"] = int((counts > 0).sum())
    q = counts[counts > 0] / counts.sum()
    res["entropy_bits"] = float(-(q * np.log2(q)).sum())
    if episodes_ids:
        # 話題が、経験した出来事1つの思い出しか（重なりが大きい）、それとも組み合わせか
        best = [max(len(t.members & e) / len(t.members | e) for e in episodes_ids) for t in topics]
        res["episode_like"] = float(np.mean([b >= 0.5 for b in best]))
        # 一度も一緒に経験していない概念の組を含む話題（新しい組み合わせ）
        novel = []
        for t in topics:
            mem = list(t.members)
            pairs = [(x, y) for i, x in enumerate(mem) for y in mem[i + 1:]]
            novel.append(any(not co[x, y] for x, y in pairs) if pairs else False)
        res["novel_combo"] = float(np.mean(novel))
    return res
