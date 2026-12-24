"""第3版の教材づくり：実際の人どうしの日本語雑談を、脳が読める形に直す。

教材は RealPersonaChat（名古屋大学・京都大学, CC BY-SA 4.0）。
初対面の2人がテキストで雑談した約1万4千本の記録。返事の型や仲間分けは
一切書かず、「誰かがこう言ったら、次の人はこう言った」という流れだけを使う。

    python experiments/v3_corpus.py            # なければ取ってきて results/v3_corpus.npz を作る

単語の切れ目だけは形態素解析器 fugashi（unidic-lite）に頼る。
赤ちゃんが音の切れ目を覚える段階は、ここでは飛ばしている（README に明記）。
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/nu-dialogue/real-persona-chat/archive/refs/tags/v1.0.0.zip"
EXT = ROOT / "data" / "external" / "real-persona-chat"
OUT = ROOT / "results" / "v3_corpus.npz"

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL = ["<pad>", "<?>", "<始>", "<終>"]


def fetch() -> Path:
    d = EXT / "real-persona-chat-1.0.0" / "real_persona_chat" / "dialogues"
    if d.exists():
        return d
    print("教材を取ってきます:", URL)
    data = urlopen(URL, timeout=300).read()
    EXT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(EXT)
    return d


def tokenize_all(d: Path):
    import fugashi
    tg = fugashi.Tagger()
    dialogues = []
    for f in sorted(d.glob("*.json")):
        js = json.loads(f.read_text(encoding="utf-8"))
        turns = []
        for u in js["utterances"]:
            spk = u["interlocutor_id"]
            toks = [w.surface for w in tg(u["text"].strip())]
            if not toks:
                continue
            # 同じ人が続けて送ったものは1つの発言にまとめる
            if turns and turns[-1][0] == spk:
                turns[-1][1].extend(toks)
            else:
                turns.append([spk, toks])
        dialogues.append([t[1] for t in turns])
    return dialogues


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--test", type=int, default=400)
    a = ap.parse_args()
    dialogues = tokenize_all(fetch())
    cnt = Counter(w for dl in dialogues for u in dl for w in u)
    words = SPECIAL + [w for w, c in cnt.most_common(a.vocab - len(SPECIAL)) if c >= 3]
    idx = {w: i for i, w in enumerate(words)}
    utt, dlg = [], []
    for k, dl in enumerate(dialogues):
        for u in dl:
            utt.append(np.array([idx.get(w, UNK) for w in u], dtype=np.int16))
            dlg.append(k)
    lens = np.array([len(u) for u in utt])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(dialogues))
    test = np.zeros(len(dialogues), bool)
    test[order[:a.test]] = True
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, words=np.array(words), flat=np.concatenate(utt), lens=lens,
                        dlg=np.array(dlg, np.int32), test_dlg=test)
    cov = 1 - sum(int((u == UNK).sum()) for u in utt) / lens.sum()
    print(f"会話 {len(dialogues)} 本 / 発言 {len(utt)} / 語 {lens.sum()} / 覚える語 {len(words)} (教材の{cov:.1%}をカバー)")


if __name__ == "__main__":
    main()
