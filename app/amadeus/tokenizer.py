"""日本語の文を「ことばのかたまり」に区切る。

辞書は使わず、文字の種類（漢字・ひらがな・カタカナ・英数字・記号）が
変わるところで区切るだけの単純な方法。
  「今日は元気ですか？」 → 今日 / は / 元気 / ですか?
赤ちゃんが音のまとまりを手がかりに単語を覚えていくのと同じく、
厳密な品詞分解ではなく、だいたいのまとまりで十分とする。
"""

from __future__ import annotations

import unicodedata


# 漢字のあとに来たとき、送り仮名ではなく助詞とみなすひらがな
PARTICLES = set("はがをにでともへやかの")


def _kind(ch: str) -> str:
    if ch.isspace():
        return "space"
    code = ord(ch)
    if 0x3040 <= code <= 0x309F:
        return "hira"
    if 0x30A0 <= code <= 0x30FF or ch == "ー":
        return "kata"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or ch in "々〆ヶ":
        return "kanji"
    if ch.isalnum():
        return "alnum"
    return "punct"


def tokenize(text: str) -> list[str]:
    """区切った上で、句読点や「?」「!」は直前のことばにくっつける。
    （「。」のような何にでも続く記号を独立させると、次に何を言うかが決めにくくなるため）"""
    merged: list[str] = []
    lead = ""   # 文頭の記号（「……あんまり」の「……」）は次のことばにくっつける
    for t in _split(text):
        if lead:
            t, lead = lead + t, ""
        if all(_kind(ch) == "punct" for ch in t) and not merged:
            lead = t
            continue
        if merged and all(_kind(ch) == "punct" for ch in t):
            merged[-1] += t
        elif (merged and _kind(t[0]) == "hira" and _kind(merged[-1][-1]) == "kanji"
              and t[0] not in PARTICLES):
            # 送り仮名（「好き」「決まって」）は漢字にくっつける
            merged[-1] += t
        else:
            merged.append(t)
    if lead:
        merged.append(lead)
    return merged


def _split(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).strip()
    tokens: list[str] = []
    buf, prev = "", None
    for ch in text:
        k = _kind(ch)
        # 記号は1文字ずつ。それ以外は同じ種類が続く限りつなげる
        if k == prev and k not in ("punct", "space"):
            buf += ch
            continue
        if buf and prev != "space":
            tokens.append(buf)
        buf, prev = ch, k
    if buf and prev != "space":
        tokens.append(buf)
    return tokens


def join(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if out and out[-1].isascii() and out[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            out += " "
        out += t
    return out
