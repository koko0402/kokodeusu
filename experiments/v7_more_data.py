"""ほかの日本語会話データを教材に足して、返事を選ぶ力（難しい10択）が伸びるかを見る。

    python experiments/v7_more_data.py                  # 映画の会話 + 日常会話を足す
    python experiments/v7_more_data.py --use jmrd       # 映画の会話だけ足す

足す教材（どちらも人が書いた会話。生成AIが作った会話は使わない）
  - JMRD（京都大学, 映画をすすめる会話 約5,000本, CC BY-SA 4.0）
      https://github.com/ku-nlp/JMRD
  - 日本語日常対話コーパス（東北大学ほか, 5話題 約5,000本, CC BY-NC-ND 4.0）
      https://github.com/jqk09a/japanese-daily-dialogue
      営利目的では使えず、改変したものを配れない。データも、これで学んだ場の重みも
      リポジトリに入れない（data/external/ と results/*.npz は git の対象外）。

覚える語（8,000語）・語順と結びつきの細胞は第4版のものをそのまま使い、意味の場だけを
学び直す。試験は第4版と同じ RealPersonaChat の試験用の会話（教材には一度も入れない）。
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
EXT = ROOT / "data" / "external"
SRC = {
    "jmrd": ("https://github.com/ku-nlp/JMRD/archive/refs/heads/main.zip", "JMRD-main"),
    "jdd": ("https://github.com/jqk09a/japanese-daily-dialogue/archive/refs/heads/main.zip",
            "japanese-daily-dialogue-main"),
}


def fetch(key):
    url, top = SRC[key]
    d = EXT / top
    if not d.exists():
        print("取ってきます:", url, flush=True)
        with zipfile.ZipFile(io.BytesIO(urlopen(url, timeout=300).read())) as z:
            z.extractall(EXT)
    return d


def read_dialogues(key):
    """[[(話し手, 文), ...], ...] の形にそろえる。"""
    d = fetch(key)
    out = []
    if key == "jmrd":
        for part in ("train", "valid", "test"):
            for dl in json.loads((d / "data" / f"{part}.json").read_text(encoding="utf-8")):
                out.append([(u["speaker"], u["text"]) for u in dl["dialog"]])
    else:
        for f in sorted((d / "data").glob("topic*.json")):
            for dl in json.loads(f.read_text(encoding="utf-8")):
                out.append([(u["speaker"], u["utterance"]) for u in dl["utterances"]])
    return out


def to_ids(dialogues, words):
    """v3_corpus と同じ切り方で単語に分け、第4版の8,000語の番号にする（ない語は <?>）。"""
    import fugashi
    tg = fugashi.Tagger()
    idx = {w: i for i, w in enumerate(words)}
    utts, unk, total = [], 0, 0
    for dl in dialogues:
        turns = []
        for spk, text in dl:
            toks = [w.surface for w in tg(text.strip())]
            if not toks:
                continue
            if turns and turns[-1][0] == spk:  # 同じ人が続けて送ったものは1つにまとめる
                turns[-1][1].extend(toks)
            else:
                turns.append([spk, toks])
        ids = [np.array([idx.get(w, 1) for w in t[1]], np.int64) for t in turns]
        unk += sum(int((u == 1).sum()) for u in ids)
        total += sum(len(u) for u in ids)
        utts.append(ids)
    return utts, 1 - unk / max(total, 1)


def build(use):
    """元の教材に use の会話を足し、(utts, 会話番号, 元の学習場面, 足した学習場面, 調整用, 試験, 細胞, 発火, 教材の情報)。"""
    from brain.core.flow import FlowCells
    from experiments.v3_stage1 import load_corpus, pairs
    from experiments.v4_train import split
    words, utts, dlg, test = load_corpus()
    P, Va, T = split(utts, dlg, test)  # 分け方は元の教材だけで決める（試験・調整用は第4版と同じ）
    info = {"RealPersonaChat": {"会話": int(dlg.max()) + 1, "発言": len(utts)}}
    utts = list(utts)
    dlg_all = [dlg]
    nd = int(dlg.max()) + 1
    for key in [k for k in use.split(",") if k]:
        extra, cov = to_ids(read_dialogues(key), words)
        n_utt = sum(len(x) for x in extra)
        info[key] = {"会話": len(extra), "発言": n_utt, "覚えている語で表せた割合": round(cov, 3)}
        print(key, info[key], flush=True)
        for k, dl in enumerate(extra):
            utts.extend(dl)
            dlg_all.append(np.full(len(dl), nd + k, np.int32))
        nd += len(extra)
    dlg2 = np.concatenate(dlg_all)
    keep = np.zeros(nd, bool)
    keep[int(dlg.max()) + 1:] = True
    P2 = np.concatenate([P, pairs(utts, dlg2, keep)]) if nd > int(dlg.max()) + 1 else P
    info["学習の場面"] = {"元": len(P), "足したあと": len(P2)}
    print(info["学習の場面"], flush=True)
    z = np.load(R / "v4_flow.npz")
    cells = FlowCells(len(words))
    cells.load_state(z)
    fired = cells.hear(utts)
    va = Va[np.random.default_rng(4).choice(len(Va), 1500, replace=False)]
    te = T[np.random.default_rng(5).choice(len(T), 3000, replace=False)]
    return utts, dlg2, P, P2, va, te, cells, fired, info, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="jmrd,jdd")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    from brain.core.flow import FlowField
    from experiments.v4_train import train
    from experiments.v6_field import hard_ten

    utts, dlg2, P, P2, va, te, cells, fired, info, z = build(a.use)
    old = FlowField(cells.n, seed=int(z["seed"]))
    old.load_state(z)
    res = {"教材": info,
           "第4版（元の教材だけ）": {"調整用": hard_ten(old, fired, utts, va, dlg2),
                              "試験": hard_ten(old, fired, utts, te, dlg2)}}
    print(res, flush=True)
    del old
    field = FlowField(cells.n, d=a.d, seed=0)
    train(field, fired, P2, dlg2, epochs=a.epochs)
    name = "+" + "+".join(a.use.split(","))
    res[name] = {"調整用": hard_ten(field, fired, utts, va, dlg2), "試験": hard_ten(field, fired, utts, te, dlg2)}
    print(res, flush=True)
    tag = a.use.replace(",", "_")
    np.savez(R / f"v7_flow_{tag}.npz", cond="full", seed=0, **cells.state(), **field.state())
    (R / f"v7_more_data_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
