"""think_day.json と本試験の結果から、頭の中を再生できるページ think/index.html を作る。"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from think_day import S1, HIDE
R = ROOT / "results"
log = json.loads((R / "think_day.json").read_text(encoding="utf-8"))
nodes = []
for c, ch in enumerate(S1):
    for s in ch:
        key = s.replace("{a}が", "").replace("{b}が", "").replace("{b}に", "").replace("{a}に", "")
        nodes.append({"key": key, "label": key.replace("ました", "た").replace("濡れた", "濡れた"), "two": "{b}" in s})
base = [[c * 4 + k, c * 4 + k + 1] for c in range(3) for k in range(3) if (c, k) != HIDE]
# 質問の文（〜たらどうなるの？）を、地図の点と照らし合わせられる形にする
for s in log:
    if s["種類"] == "聞く":
        s["key"] = s["文"].replace("たらどうなるの？", "ました")
    if s["種類"] in ("見た", "答え"):
        s["はじまり"] = s["文"]
extra = json.loads((R / "v14_page.json").read_text(encoding="utf-8"))
start = next((i for i, s in enumerate(log) if s["種類"] == "話す"), 0)
data = {"nodes": nodes, "base": base, "log": log, "start": start, **extra}
t = (ROOT / "think" / "template.html").read_text(encoding="utf-8")
(ROOT / "think" / "index.html").write_text(t.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
