"""人工脳と暮らす（対話つきのデモ）。

    python live.py            # 個体0の脳で始める
    python live.py --seed 1   # 別の個体

脳は入力がなくてもずっと考えていて、心の中のひと言を表示します。
さみしくなったり、気になっていたことに気づいたりすると、自分から話しかけてきます。
言葉を打ちこむと、知っている言葉だけを聞き取ります（経験ファイルにある言葉）。

  /状態        いまの身体と気持ちの状態、気になっていること
  /寝る 30     30秒眠る（海馬の再生で、今日のことを皮質へ移す）
  /言葉        知っている言葉の一覧
  /終わり      終わる

※ 計算が実時間より遅いと、表示の「秒」は脳の中の時間で進みます。
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from brain.core.agent import make_agent  # noqa: E402


QWORDS = ("何", "なに", "なん", "どこ", "だれ", "誰", "いつ", "どんな", "どう")


def tokenize(text: str, vocab: list[str]) -> tuple[list[str], list[str]]:
    """スペースなしの日本語でも、知っている言葉を長い順に見つけて取り出す。"""
    words, unknown = [], []
    vs = sorted(vocab, key=len, reverse=True)
    particles = set("がのをにとはもでへやねよなかだ")   # 助詞などの1文字は、知らない言葉として表示しない
    for chunk in text.replace("、", " ").replace("。", " ").split():
        i = 0
        miss = ""
        while i < len(chunk):
            for v in vs:
                if chunk.startswith(v, i):
                    if miss:
                        unknown.append(miss)
                        miss = ""
                    words.append(v)
                    i += len(v)
                    break
            else:
                if chunk[i] in particles and not miss:
                    i += 1
                    continue
                miss += chunk[i]
                i += 1
        if miss:
            unknown.append(miss)
    return words, unknown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--awake-lr", type=float, default=0.0, help="起きて考えながら学ぶ速さ（0.05 など。遅くなる）")
    ap.add_argument("--quiet", action="store_true", help="心の中のひと言を表示しない")
    ap.add_argument("--wide", action="store_true",
                    help="考えの舞台を以前の設定（皮質→舞台の結合 3.0）に戻す。既定は E8 の小さいかたまり（1.5）")
    ap.add_argument("--words", action="store_true", help="文にせず、言葉を並べるだけで話す（E15 より前の話し方）")
    ap.add_argument("--old-reply", action="store_true", help="返事を、聞いた言葉から思い出して答えるのではなく、次に考えたことにする（E20 より前）")
    ap.add_argument("--base", action="store_true",
                    help="元の経験ファイルだけで学んだ脳を使う。既定は、さみしい・知りたい出来事を足した脳（E10）")
    a = ap.parse_args()
    f = ROOT / "results" / f"assoc_seed{a.seed}.npz"
    sys.path.insert(0, str(ROOT / "experiments"))
    if not f.exists():
        print("学習ずみの連想がないので、先に学習します（数分かかります）…")
        import common as C
        C.load_thinker(a.seed)
    if not a.base:
        fp = ROOT / "results" / f"assoc_plus_seed{a.seed}.npz"
        if not fp.exists():
            print("さみしい・知りたい出来事を足した経験を学びます（数分かかります）…")
            import common as C
            th = C.learn(C.load_episodes(ROOT / "data" / "experiences_plus.txt"), 3, a.seed)
            np.savez_compressed(fp, w=th.assoc.w, concepts=np.array(th.concepts))
        f = fp
    d = np.load(f)
    ag = make_agent(list(d["concepts"]), d["w"], seed=a.seed, awake_lr=a.awake_lr)
    if not a.wide:
        ag.brain.cfg.w_cg = 1.5   # 実験E8：一度に燃える概念を約6→3に減らすと、話題が広がり逆戻りが減った
    if not a.words:
        from brain.core.language import make_language
        ag.lang = make_language(extra_words=ag.brain.concepts, seed=a.seed)   # 実験E15・E16：文にして話す
    vocab = list(ag.brain.concepts)
    q: queue.Queue = queue.Queue()

    def reader():
        for line in sys.stdin:
            q.put(line.strip())
        q.put("/終わり")
    threading.Thread(target=reader, daemon=True).start()
    print("人工脳が起きました。話しかけるときは言葉を打ってください（/状態 /寝る /言葉 /終わり）。脳が話しかけてきたあとに「どうして？」と聞くと、理由を答えます。\n")
    alone = 0

    def show(s):
        t = s.t_ms / 1000
        if s.aloud:
            print(f"\n★ {t:6.1f}秒 「{s.sentence or ' '.join(s.words)}」　（{s.reason}）\n", flush=True)
        elif not a.quiet:
            print(f"   {t:6.1f}秒 （心の中）{' '.join(s.words)}", flush=True)

    while True:
        try:
            line = q.get_nowait()
        except queue.Empty:
            line = None
        if line:
            if line.startswith("/終わり"):
                break
            if line.startswith("/状態"):
                b = ag.dr.body
                print("   状態: " + "、".join(f"{k} {v:.2f}" for k, v in b.items())
                      + "　気になっていること: " + ("、".join(f"{x}→{y}" for x, y, _ in ag.dr.pairs) or "なし"))
                continue
            if line.startswith("/言葉"):
                print("   " + " ".join(vocab))
                continue
            if line.startswith("/寝る"):
                sec = float(line.split()[1]) if len(line.split()) > 1 else 30.0
                print(f"   （{sec:.0f}秒 眠ります…）", flush=True)
                rep = ag.sleep(int(sec * 1000))
                print("   （起きました。夢に出てきた: " + "、".join(ag.brain.concepts[i] for i in np.argsort(-rep)[:5]) + "）")
                continue
            if ("どうして" in line or "なぜ" in line or "なんで" in line) and ag.lang is not None:
                e = ag.explain()
                print(f"\n★ 「{e}」　（理由を聞かれたので答えた）\n" if e else
                      "\n★ 「……」　（理由をうまく言葉にできない）\n", flush=True)
                continue
            words, unknown = tokenize(line, vocab)
            unknown = [u for u in unknown if u.strip("？?がのをにはもでへやねよなかだ") and
                       not u.strip("？?がのをにはもでへやねよなかだ").startswith(QWORDS)]
            if unknown:
                print("   （知らない言葉: " + "、".join(unknown) + "）")
            if words:
                found = ag.hear(words, from_person=True)
                alone = 0
                print("   （聞きとった: " + " ".join(words) + "）"
                      + ("　…え、" + "、".join(f"{x}のあとに{y}？" for x, y, _ in found) if found else ""))
                if not a.old_reply:
                    # H32：聞いた言葉を手がかりに思い出して答える（いまの考えの続きではなく）
                    ans, sent = ag.answer(words)
                    ag._reply_pending = False
                    if ans:
                        why = "聞かれたことを思い出して答えた" if any(q in line for q in QWORDS) or line.rstrip().endswith(("？", "?")) \
                            else "聞いたことから思い出して返事をした"
                        print(f"\n★ 「{sent}」　（{why}）\n", flush=True)
        t0 = time.perf_counter()

        def body(t, b, base=alone):
            b["さみしさ"] = min(1.0, (base + t) / 60000)        # 1分ひとりでいると、さみしさが最大に
            b["眠気"] = min(1.0, b.get("眠気", 0.0) + 100 / 600000)  # 10分で眠気が最大に
            b["疲れ"] = 0.5 * b["眠気"]
        ag.live(500, body, on_say=show)
        alone += 500
        el = time.perf_counter() - t0
        if el < 0.5:
            time.sleep(0.5 - el)
    print("おやすみなさい。")


if __name__ == "__main__":
    main()
