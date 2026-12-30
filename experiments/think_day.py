"""「自分で考えて話す」1日を通しで動かし、頭の中と言ったことを全部記録する。

    python experiments/think_day.py            # results/think_day.json に記録
    python experiments/think_day.py --seed 3

昨日まで：ふつうの出来事のつながりを、となり合う2つずつ、ばらばらの日に見聞きする（つながり3本、1か所だけ聞かせない）。
今日   ：朝に出来事を3つ見る。そのあとは入力なし。何を考え、何を言い、何を聞くかは脳が決める。
         質問が出たら、近くの人が本当の続きを1つ答える。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from brain.core.mind import Mind
NAMES = ["ノヴァ", "ニア", "ネオ", "シェエ", "母", "父", "兄", "妹"]
# つながり（1人の出来事は {a}、2人の出来事は {a}{b}）。最後の True は、わざと聞かせないつながり
S1 = [["{a}が傘を忘れました", "{a}が雨に濡れました", "{a}が熱を出しました", "{a}が薬を探しました"],
      ["{a}が夜空を眺めました", "{a}が星を見つけました", "{a}が時間を忘れました", "{a}が学校に遅れました"],
      ["{a}が{b}に本を貸しました", "{b}が{a}にお礼を伝えました", "{a}が{b}に花を見せました", "{b}が{a}に写真を見せました"]]
HIDE = (0, 2)          # 「熱を出しました」の次は聞かせない


def fill(s, a, b):
    from brain.core.mind import parse
    return parse(s.format(a=a, b=b))[0]


def childhood(m, rng, reps=3):
    """昨日まで。となり合う2つずつの場面と、まわりの人の話し方を聞く。"""
    sc = [(c, k) for c in range(3) for k in range(3) for _ in range(reps)]
    for i in rng.permutation(len(sc)):
        c, k = sc[i]
        a, b = (str(x) for x in rng.choice(NAMES, 2, replace=False))
        x, y = fill(S1[c][k], a, b), fill(S1[c][k + 1], a, b)
        if (c, k) == HIDE:
            m.see(x)
        else:
            m.see(x)
            m._words(y)
            m.t.hear(m.toks(y))
        for j in (k, k + 1):
            a, b = (str(x) for x in rng.choice(NAMES, 2, replace=False))
            m.overhear(fill(S1[c][j], a, b), "予想")
            m.overhear(fill(S1[c][j], b, a), "聞く")
    m.t.compare(200)
    m.sleep()
    m.t.fresh[:] = 0.2


def true_next(msg):
    """近くの人（世界）の答え。"""
    for c in S1:
        for k in range(3):
            for a in NAMES:
                for b in (NAMES if "{b}" in c[k] else ["-"]):
                    if a != b and sorted(fill(c[k], a, b)) == sorted(msg):
                        return c[k + 1].format(a=a, b=b)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default="think_day.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    m = Mind(seed=a.seed)
    t0 = time.time()
    childhood(m, rng)
    print(f"昨日まで {time.time() - t0:.0f}秒")
    log = []
    for s in ("ニアが傘を忘れました", "父が夜空を眺めました", "ネオがシェエに本を貸しました"):
        from brain.core.mind import parse
        m.see(parse(s)[0])
        log.append({"種類": "見た", "文": s})
        print("見た  ", s)
    txt = lambda x: "".join(w + f for w, f in x) + "た" if x else None
    for i in range(a.steps):
        kind, said, th = m.live()
        e = {"種類": kind, "文": said, "話題": txt(th["話題"]), "はじまり": txt(th.get("はじまり")), "先": [txt(x) for x in th["先"]],
             "分からない": txt(th["分からない"]), "仮説": txt(th["仮説"]), "取り下げ": txt(th["取り下げ"])}
        log.append(e)
        print(f"{kind}  {said or '……'}    （頭の中：{e['はじまり']} → {' → '.join(e['先'] or ['（思いつかない）'])}{' → ？' if e['分からない'] else ''}）", flush=True)
        if kind == "聞く":
            q, ans = m.waiting, true_next(m.waiting)
            m.waiting = None
            if ans:
                m.see(q)
                m.see(parse(ans)[0], cont=True)
                log.append({"種類": "答え", "文": ans})
                print("答え  ", ans)
            else:
                m.t.nothing_after(q)
                log.append({"種類": "答え", "文": "そのあとは、とくに何もなかったよ"})
                print("答え   （とくに何もなかった）")
    (ROOT / "results" / a.out).write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
