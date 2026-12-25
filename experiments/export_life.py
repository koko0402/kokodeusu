"""長期実験の記録を、箱庭ビューア用の JSON に書き出す（個体の重みは含めない）。

出力 /mnt/project-files/life/<条件>_seed<s>.json
  turns   [{day, t, phase, speaker, to, kind, text, words, understood, mood}]
  events  [{day, t, agent, event, valence}]   体の状態からの出来事（朝ごはん・実験など）と快・不快
  reads   [{day, t, agent, title}]            図書館で本を読んだ記録
  days    日ごとのまとめ（life_days.py の days.json と同じ）

    python experiments/export_life.py           # 1回書き出す
    python experiments/export_life.py --loop    # 5分ごとに書き出し続ける
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain.core.life import phase_of  # noqa: E402

SHARE = Path("/mnt/project-files")


def export(name: str = "life") -> None:
    OUT = SHARE / name
    OUT.mkdir(parents=True, exist_ok=True)
    for ck in sorted((ROOT / "results" / name).glob("*_seed*/state.pkl")):
        try:
            st = pickle.loads(ck.read_bytes())
        except Exception:  # noqa: BLE001  書き込み中なら次の回に
            continue
        turns, cnt = [], {}
        for d, sp, words, kind, text, to, und, mood in st["all_log"]:
            t = cnt.get(d, 0)
            cnt[d] = t + 1
            turns.append({"day": d, "t": t, "phase": phase_of(t), "speaker": sp, "to": to, "kind": kind,
                          "text": " ".join(text or []), "words": words, "understood": und, "mood": mood})
        names = [a.name for a in st["agents"]]
        events = [{"day": d, "t": t, "agent": names[k], "event": e, "valence": v}
                  for k, b in enumerate(st["life"].bodies) for (d, t, e, v) in b.log]
        # 図書館の記録には日付がないので、日ごとの読んだ文の累計（1回3文）で日に割り当てる
        reads, seen = [], {}
        for (t, name, title) in st["lib"].log:
            k = seen.get(name, 0)
            seen[name] = k + 1
            day = next((m["day"] for m in st["days"] if m["read"].get(name, 0) >= 3 * (k + 1)), None)
            if day is not None:
                reads.append({"day": day, "t": t, "agent": name, "title": title})
        data = {"run": ck.parent.name, "agents": names, "day_len": 50,
                "phases": [[0, "朝"], [4, "学校"], [28, "放課後"], [40, "家"], [45, "夜"]],
                "days_done": st["day"], "turns": turns, "events": events, "reads": reads, "days": st["days"]}
        tmp = OUT / f".{ck.parent.name}.json.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(OUT / f"{ck.parent.name}.json")
        # 別のセッションでも続きから再開できるように、保存した状態も写しておく
        sd = OUT / "state" / ck.parent.name
        sd.mkdir(parents=True, exist_ok=True)
        if (sd / "state.pkl").exists() and (sd / "state.pkl").stat().st_mtime >= ck.stat().st_mtime:
            continue
        tmp = sd / ".state.pkl.tmp"
        tmp.write_bytes(ck.read_bytes())
        tmp.replace(sd / "state.pkl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--set", default="life", help="results/<set>/ を共有フォルダの <set>/ に書き出す")
    args = ap.parse_args()
    while True:
        export(args.set)
        if not args.loop:
            break
        time.sleep(300)


if __name__ == "__main__":
    main()
