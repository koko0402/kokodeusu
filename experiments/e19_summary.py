"""実験E19のまとめ：何日も暮らしたあとの「覚えている」「考えが広い」「考えがつながっている」を並べる。

e14_days_agent.py の結果（results/e14_days_seed*{tag}.json）から、設定ごとに3つを数える。
  ・広さ：4〜5日目に考えの舞台に出た概念の種類（1日あたり）
  ・思い出し：5日目の夜のあと、5日分の出来事を思い出せた割合（海馬あり）
  ・つながり：1秒ごとの舞台で、新しく出てきた概念が、直前の1秒に燃えていた概念のどれかと
    同じ出来事で一緒に経験したことがある割合。（ばらばら）は、その日の1秒ごとの並びを
    でたらめに入れかえたときの同じ割合。つながりが（ばらばら）より高いほど、考えが連想で
    つながって移っている

    python experiments/e19_summary.py
"""
import glob
import json
import re

import numpy as np

import common as C
from days import load_days
base=C.load_episodes(C.ROOT/'data'/'experiences_plus.txt'); days=load_days(C.ROOT/'data'/'days.txt')
co=set()
for e in base+[e for d in days for e in d]:
    for a in e:
        for b in e:
            if a!=b: co.add((a,b))
def link(o):
    r=[]
    for a,b in zip(o,o[1:]):
        new=set(b)-set(a)
        if a and new: r+= [any((x,y) in co for y in a) for x in new]
    return r
out = {}
tags=sorted({re.sub(r'e14_days_seed\d','',f.split('/')[-1])[:-5] for f in glob.glob(str(C.ROOT / 'results' / 'e14_days_seed*.json'))})
rng=np.random.default_rng(0)
for t in tags:
  rows=[]
  for s in (0,1,2):
    try: d=json.load(open(C.ROOT / 'results' / f'e14_days_seed{s}{t}.json'))
    except: continue
    D=d['days']; L=[];R=[]
    for x in D:
        o=x['on_per_s']; L+=link(o); sh=list(o); rng.shuffle(sh); R+=link(sh)
    rows.append((np.mean([x['unique_on'] for x in D[3:]]), np.mean(D[-1]['recall_by_day']), np.mean(L), np.mean(R), np.mean([x['silent_s'] for x in D])))
  r=np.array(rows)
  out[t or "(なし)"] = {"n": len(rows), "breadth_d45": float(r[:,0].mean()), "recall": float(r[:,1].mean()),
                       "linked": float(r[:,2].mean()), "linked_shuffled": float(r[:,3].mean()), "silent_s": float(r[:,4].mean())}
  print(f"{t:22s} n={len(rows)} 広さ {r[:,0].mean():5.1f} 思い出し {r[:,1].mean():.2f} つながり {r[:,2].mean():.2f}（ばらばら {r[:,3].mean():.2f}） 空 {r[:,4].mean():.1f}")
(C.ROOT / "results" / "e19_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
