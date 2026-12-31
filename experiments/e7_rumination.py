"""実験E7：考えながら学ぶと、考えが堂々めぐりになるか。

舞台で燃えている概念どうしを起きている間に学習させる（thinker.awake_lr）と、
いま考えている話題の結合が強まり、その話題がますます燃えやすくなる（正のフィードバック）。
30秒、学習なし・0.02・0.05 で比べる。

    python experiments/e7_rumination.py 0
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, common as C
from brain.core.drives import run_with_drives
seed=int(sys.argv[1]); tag=sys.argv[2] if len(sys.argv)>2 else ''; out={}
for lr in [0.0,0.02,0.05]:
    th=C.load_thinker(seed); th.awake_lr=lr
    A0=th.concept_assoc()
    r=run_with_drives(th,None,30000)
    met,T=C.measure(th,r['g_hz'])
    A1=th.concept_assoc()
    halves=[C.measure(th,r['g_hz'][:750])[0], C.measure(th,r['g_hz'][750:])[0]]
    out[str(lr)]={'topics_per_min':met.get('topics_per_min'),'repeat':met.get('repeat_rate'),'unique':met.get('unique_concepts'),
                  'first_half_tpm':halves[0].get('topics_per_min'),'second_half_tpm':halves[1].get('topics_per_min'),
                  'assoc_change':float(np.abs(A1-A0).sum()/A0.sum()), 'follow':met.get('follow_topic'),'null':met.get('null_random_time')}
    print(seed,lr,out[str(lr)],flush=True)
(C.ROOT / 'results' / f'e7_rumination_seed{seed}{tag}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
