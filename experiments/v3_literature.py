"""第3版：青空文庫の文学作品を、脳が読める形に直す。

    python experiments/v3_literature.py      # → results/v3_lit.npz

著作権の切れた作品（作品・人物とも著作権なし、新字新仮名、日本の小説 NDC 913）だけを使う。
脳に渡すのは「ある文のあとに、どんな文が来たか」の流れだけ。
会話文（「」）が続く所は「誰かが言ったら、次にこう返した」として、地の文は
「この出来事のあとに、こうなった」として、同じ予想野に読ませる。
"""
from __future__ import annotations

import csv
import io
import re
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXT = ROOT / "data" / "external" / "aozora"
OUT = ROOT / "results" / "v3_lit.npz"
LIST = "https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip"
AUTHORS = ["太宰治", "芥川竜之介", "坂口安吾", "宮本百合子", "菊池寛", "織田作之助", "夏目漱石",
           "宮沢賢治", "新美南吉", "岡本かの子", "佐々木邦", "山本周五郎", "豊島与志雄", "森鴎外"]
PER_AUTHOR = 30


def works():
    EXT.mkdir(parents=True, exist_ok=True)
    lp = EXT / "list.csv"
    if not lp.exists():
        with zipfile.ZipFile(io.BytesIO(urlopen(LIST, timeout=120).read())) as z:
            lp.write_bytes(z.read(z.namelist()[0]))
    rows = list(csv.DictReader(open(lp, encoding="utf-8-sig")))
    out, n = [], {}
    for r in rows:
        name = r["姓"] + r["名"]
        if (name in AUTHORS and r["文字遣い種別"] == "新字新仮名" and r["作品著作権フラグ"] == "なし"
                and r["人物著作権フラグ"] == "なし" and r["役割フラグ"] == "著者"
                and r["分類番号"].startswith("NDC 913") and r["テキストファイルURL"].endswith(".zip")
                and n.get(name, 0) < PER_AUTHOR):
            n[name] = n.get(name, 0) + 1
            out.append((name, r["作品名"], r["テキストファイルURL"]))
    return out


def fetch_text(url: str) -> str:
    p = EXT / Path(url).name
    if not p.exists():
        p.write_bytes(urlopen(url, timeout=60).read())
        time.sleep(0.3)
    with zipfile.ZipFile(p) as z:
        name = [x for x in z.namelist() if x.endswith(".txt")][0]
        raw = z.read(name)
    t = raw.decode("cp932", errors="ignore")
    parts = re.split(r"-{20,}", t)                 # 見出しの記号の説明を外す
    body = parts[2] if len(parts) >= 3 else t
    body = body.split("底本：")[0]
    body = re.sub(r"《[^》]*》", "", body)          # ルビ
    body = re.sub(r"［＃[^］]*］", "", body)        # 入力者の注記
    body = body.replace("｜", "")
    return body


def sentences(body: str):
    """文に分ける。（会話か, 文）の並び。"""
    out = []
    for line in body.splitlines():
        line = line.strip().replace("\u3000", "")
        if not line:
            continue
        for m in re.finditer(r"「[^「」]{1,200}」|[^「」。！？]+[。！？]?", line):
            s = m.group(0).strip()
            if len(s) < 2:
                continue
            if s.startswith("「"):
                out.append((True, s[1:-1]))
            else:
                out.append((False, s))
    return out


def main():
    import fugashi
    from experiments.v3_stage1 import load_corpus
    tg = fugashi.Tagger()
    words, *_ = load_corpus()
    idx = {w: i for i, w in enumerate(words)}
    W = works()
    print(f"作品 {len(W)} 本")
    heard, reply, kind, src, unk, tot = [], [], [], [], 0, 0
    for k, (author, title, url) in enumerate(W):
        try:
            ss = sentences(fetch_text(url))
        except Exception as e:  # noqa: BLE001
            print("  取れず:", title, e)
            continue
        toks = []
        for _, s in ss:
            t = np.array([idx.get(w.surface, 1) for w in tg(s)][:40], np.int16)
            unk += int((t == 1).sum())
            tot += len(t)
            toks.append(t)
        for i in range(1, len(ss)):
            if len(toks[i]) == 0 or len(toks[i - 1]) == 0:
                continue
            both_talk = ss[i][0] and ss[i - 1][0]
            heard.append(toks[i - 1])
            reply.append(toks[i])
            kind.append(1 if both_talk else 0)
            src.append(k)
        if k % 50 == 0:
            print(f"  {k}/{len(W)} {author}『{title}』 流れ {len(heard)}", flush=True)
    np.savez_compressed(OUT, h_flat=np.concatenate(heard), h_len=np.array([len(x) for x in heard]),
                        r_flat=np.concatenate(reply), r_len=np.array([len(x) for x in reply]),
                        kind=np.array(kind, np.int8), src=np.array(src, np.int32),
                        titles=np.array([f"{a}『{t}』" for a, t, _ in W]))
    print(f"流れ {len(heard)}（会話どうし {int(np.sum(kind))}）/ 覚えている語で読めた割合 {1 - unk / tot:.1%}")
    print("保存:", OUT)


if __name__ == "__main__":
    main()
