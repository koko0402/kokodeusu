"""会話ファイルの読み込み。

1行に1つ、次のどれかの形で書く。# で始まる行は無視する。

    言われたこと => 返すこと
    [感情] 言われたこと => 返すこと      … その感情のときだけの返し方
    [感情] => 自分から言うこと           … その感情のとき、自分から話しかける言葉
"""

from __future__ import annotations

import re
from pathlib import Path

from .emotion import EMOTIONS
from .tokenizer import tokenize

TAG = re.compile(r"^\[(.+?)\]\s*")


def parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("#") or "=>" not in line:
        return None
    emotion = None
    m = TAG.match(line)
    if m:
        emotion = m.group(1).strip()
        if emotion not in EMOTIONS:
            raise ValueError(f"知らない感情です：{emotion}（使えるのは {'・'.join(EMOTIONS)}）")
        line = line[m.end():]
    h, r = (x.strip() for x in line.split("=>", 1))
    if not r or (not h and not emotion):
        return None
    return tokenize(h), tokenize(r), emotion


def load(path: Path):
    pairs = []
    for i, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            p = parse_line(raw)
        except ValueError as e:
            raise ValueError(f"{path} の {i} 行目：{e}") from None
        if p:
            pairs.append(p)
    return pairs
