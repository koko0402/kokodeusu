"""考え続ける脳と、ターミナルで話す。

    python experiments/chat_think.py            # 昨日までの経験を覚えさせてから始める（最初だけ数分）
    python experiments/chat_think.py --blank    # 何も知らない状態から始める

話しかけ方
    ニアが傘を忘れました          出来事を教える
    >ニアが雨に濡れました         その続きに起きたことを教える（質問されたあとは > なしで続きになる）
    ニアが傘を忘れたらどうなるの？  先を聞く
    なんでニアが熱を出したの？     わけを聞く
    （何も打たずに Enter）        そのまま考えさせる。言いたくなったら自分から話す
    /頭の中   考えたことの表示を切りかえる     /寝る   夜にする     /終わり
文は「〜が（〜に）（〜を）〜ました」の形。はじめての語も使える（150語まで）。
"""
from __future__ import annotations
import argparse, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from brain.core.mind import Mind, parse
from think_day import childhood, fill, S1
SAVE = ROOT / "results" / "mind.pkl"


def show(th):
    t = lambda x: "".join(w + f for w, f in x) + "た"
    if not th.get("はじまり"):
        return "（ぼんやりしている）"
    return "（頭の中：" + " → ".join([t(th["はじまり"])] + [t(x) for x in th["先"]] + (["？"] if th["分からない"] else [])) + "）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blank", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--think", type=int, default=4, help="1回の Enter で考える回数")
    a = ap.parse_args()
    if a.blank:
        m = Mind(seed=a.seed)
        for k in range(9):
            m.overhear(fill(S1[k % 3][k // 3], "ニア", "ネオ"), "予想")
            m.overhear(fill(S1[k % 3][k // 3], "ニア", "ネオ"), "聞く")
    elif SAVE.exists():
        m = pickle.loads(SAVE.read_bytes())            # 自分で保存したファイルだけを読む
    else:
        print("昨日までの出来事を覚えています。最初だけ数分かかります…", flush=True)
        m = Mind(seed=a.seed)
        childhood(m, np.random.default_rng(a.seed))
        SAVE.write_bytes(pickle.dumps(m, 5))
    inner = True
    print("準備ができました。出来事を教えるか、Enter だけ押して考えさせてください。")
    while True:
        try:
            s = input("あなた> ").strip()
        except EOFError:
            break
        if s in ("/終わり", "/quit"):
            break
        if s == "/頭の中":
            inner = not inner
            continue
        if s == "/寝る":
            m.sleep()
            print("（夜が明けました。昨日の記憶は少し薄れています）")
            continue
        if s:
            if m.waiting is not None and any(k in s for k in ("何もな", "なにもな", "知らない", "しらない", "わからない", "分からない")):
                if "な" in s and "もな" in s:
                    m.t.nothing_after(m.waiting)
                m.waiting = None
                print("脳> ……")
                continue
            msg, kind = parse(s.lstrip(">＞"))
            if msg is None:
                print("（この形の文はまだ聞き取れません。「ニアが傘を忘れました」のように話してください）")
                continue
            if kind == "出来事":
                q = m.waiting
                if q and not any(f == "が" for _, f in msg):          # 「薬を探しました」だけの答えは、質問の人のこととして聞く
                    msg = ((q[0][0] if q[0][1] == "が" else next(w for w, f in q if f == "が"), "が"),) + msg
                about = q and ({w for w, f in msg if f in "がに"} & {w for w, f in q if f in "がに"})
                if about and s[0] not in ">＞":                       # 質問に出てきた人の話なら、答えとして聞く
                    m.see(m.waiting)
                    cont, m.waiting = True, None
                else:
                    cont = s[0] in ">＞"
                if m.see(msg, cont):
                    print("脳> （思っていたのと違う）")
            else:
                r = m.answer(msg, kind == "なんで")
                style = "話す" if kind == "なんで" else "予想"
                print("脳>", "分からない。" if r["msg"] is None or r["sure"] < 0.5 else "".join(m.t.say(r["msg"], style)))
                continue
        for _ in range(a.think):
            act, said, th = m.live()
            if inner:
                print("   ", show(th))
            if said:
                print("脳>", said)
                if act == "聞く":
                    break


if __name__ == "__main__":
    main()
