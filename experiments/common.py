"""実験で共通に使う道具：学習ずみの脳の読み込み、経験の一緒に出た表、話題の指標。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402
from brain.core.topics import cooccur, segment, topic_metrics  # noqa: E402

EXP_FILE = ROOT / "data" / "experiences.txt"


def load_episodes(path: Path = EXP_FILE) -> list[list[str]]:
    return [l.split() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def learn(episodes, epochs: int, seed: int, cls=Thinker, **kw) -> Thinker:
    concepts = sorted({w for e in episodes for w in e})
    th = cls(concepts, ThinkerConfig(seed=seed), **kw)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(episodes)):
            th.experience(episodes[i])
    th.reset_activity()
    return th


def assoc_file(seed: int) -> Path:
    """学習ずみの連想のファイル。環境変数 KOKO_ASSOC=plus なら、経験を足した脳（実験E10）を使う。"""
    tag = os.environ.get("KOKO_ASSOC", "")
    return ROOT / "results" / (f"assoc_{tag}_seed{seed}.npz" if tag else f"assoc_seed{seed}.npz")


def load_thinker(seed: int, cls=Thinker, run_seed: int | None = None, **kw) -> Thinker:
    """経験を3周学んだ脳。results/assoc_seed{seed}.npz があれば読み込む（なければ学習して保存）。

    環境変数 KOKO_CFG に JSON（例 '{"w_cg": 1.5}'）を入れると、ThinkerConfig の値を上書きする
    （実験E8：舞台のかたまりを小さくした脳で、ほかの実験をやり直すため）。
    """
    f = assoc_file(seed)
    if not f.exists() and os.environ.get("KOKO_ASSOC"):
        raise FileNotFoundError(f"{f} がありません。先に experiments/learn_plus.py {seed} を実行してください")
    if not f.exists():
        th = learn(load_episodes(), 3, seed)
        np.savez_compressed(f, w=th.assoc.w, concepts=np.array(th.concepts))
    d = np.load(f)
    th = cls(list(d["concepts"]), ThinkerConfig(seed=seed if run_seed is None else run_seed), **kw)
    th.assoc.w[:] = d["w"]
    for k, v in json.loads(os.environ.get("KOKO_CFG", "{}")).items():
        setattr(th.cfg, k, v)
    return th


def context(th: Thinker, episodes=None):
    eps = episodes or load_episodes()
    co = cooccur(eps, th.index, th.m)
    E = [set(th.index[w] for w in e if w in th.index) for e in eps]
    return co, E


def measure(th: Thinker, g_hz: np.ndarray, window: int = 20, episodes=None, seed: int = 0):
    co, E = context(th, episodes)
    T = segment(g_hz)
    minutes = g_hz.shape[0] * window / 60000
    return topic_metrics(T, co, E, seed=seed, minutes=minutes), T
