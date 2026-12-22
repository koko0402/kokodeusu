"""長期実験の記録（life_seed*.json）を、箱庭ビューア（hakoniwa/）で見られる形に直す。

    python experiments/export_hakoniwa.py --src 記録のフォルダ
    python experiments/export_hakoniwa.py --src 記録のフォルダ --last 5   # 最後の5日だけ

書き出し先は hakoniwa/data.js。index.html をダブルクリックで開いても読めるよう、
JSON ではなく window.HAKONIWA に代入する形にしている。

記録から計算で補うもの
  体の状態  空腹・疲れ・さみしさ・体からくる機嫌はターンごとには保存されていないので、
            life.py と同じ計算を、出来事と会話の記録からやり直して求める。
            life.py の Body / Life の式を変えたら、replay_bodies も同じように変えること。
  読書      記録に reads（日・ターン・個体・題名）があれば使う。無いときは日ごとの
            読んだ文の数から回数だけを出す。1日1回のときの時刻は分からないので、
            10ターン目に読んだことにして見せる（題名は出さない）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TURNS = 50
MEALS = (1, 16, 41)
TAU = 10.0
SENTENCES_PER_VISIT = 3
VISIT_TURNS = (10, 20)          # 図書館が開いている時間（4〜27）のうち、読みに行く機会があるターン


def replay_bodies(names, turns_by_day, events_by_day, tau: float = TAU):
    """life.py の Life.world / _feel / sleep と同じ順で、体の状態をたどり直す。"""
    n = len(names)
    hunger, fatigue, lonely, mood = [0.5] * n, [0.0] * n, [0.0] * n, [0.0] * n
    addressed: str | None = None
    out = []
    for turns, events in zip(turns_by_day, events_by_day):
        hunger = [min(1.0, h + 0.4) for h in hunger]
        rows = []
        for t in range(TURNS):
            row = []
            for k, nm in enumerate(names):
                hunger[k] = min(1.0, hunger[k] + 0.03)
                fatigue[k] = min(1.0, fatigue[k] + 0.015)
                lonely[k] = 0.0 if nm == addressed else min(1.0, lonely[k] + 0.05)
                if t in MEALS:
                    hunger[k] = 0.0
                for _, v in events[k].get(t, []):
                    mood[k] += (v - mood[k]) / tau
                row.append([round(x, 3) for x in (hunger[k], fatigue[k], lonely[k], mood[k])])
            rows.append(row)
            addressed = turns[t][3]
        for k in range(n):
            for _, v in events[k].get(TURNS, []):
                mood[k] += (v - mood[k]) / tau
            fatigue[k] = 0.0
        rows.append([[round(x, 3) for x in (hunger[k], 0.0, lonely[k], mood[k])] for k in range(n)])
        out.append(rows)
    return out, (hunger, fatigue, lonely, mood)


def reads_by_day(j: dict, names: list[str]) -> list[list]:
    if "reads" in j:
        out: list[list] = [[] for _ in j["days"]]
        for r in j["reads"]:
            out[r["day"] - 1].append([r["t"], names.index(r["agent"]), r["title"]])
        return out
    out, prev = [], {nm: 0 for nm in names}
    for m in j["days"]:
        today = []
        for k, nm in enumerate(names):
            visits = (m["read"][nm] - prev[nm]) // SENTENCES_PER_VISIT
            prev[nm] = m["read"][nm]
            today += [[t, k, None] for t in VISIT_TURNS[:visits]]
        out.append(today)
    return out


def convert(path: Path, last: int | None) -> dict:
    j = json.loads(path.read_text(encoding="utf-8"))
    names, D = j["agents"], j["days_done"]
    turns = [[] for _ in range(D)]
    for r in j["turns"]:
        turns[r["day"] - 1].append([r["speaker"], r["kind"], r["text"], r["to"], r["understood"]])
    if any(len(t) != TURNS for t in turns):
        raise SystemExit(f"{path}: 1日が{TURNS}ターンになっていない日があります。")
    events = [[{} for _ in names] for _ in range(D)]
    for r in j["events"]:
        events[r["day"] - 1][names.index(r["agent"])].setdefault(r["t"], []).append((r["event"], r["valence"]))
    states, _ = replay_bodies(names, turns, events)
    reads = reads_by_day(j, names)
    days = []
    for d in range(max(0, D - last) if last else 0, D):
        play = {w for ev in events[d] for t in range(28, 40) for ep, _ in ev.get(t, []) for w in ep.split()}
        days.append({
            "day": d + 1, "rain": "雨" in play,
            "turns": [[names.index(s), kd, tx, names.index(a) if a else -1] for s, kd, tx, a, _ in turns[d]],
            "events": [[t, k, ep, v] for k, ev in enumerate(events[d]) for t, lst in sorted(ev.items()) for ep, v in lst],
            "reads": reads[d],
            "night": [j["days"][d]["reflections"].get(nm, []) for nm in names],
            "state": states[d],
        })
    return {"id": path.stem, "label": f"{int(path.stem.rsplit('seed', 1)[-1]) + 1}組目", "names": names, "days": days}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "results" / "life", help="life_seed*.json のあるフォルダ")
    ap.add_argument("--out", type=Path, default=ROOT / "hakoniwa" / "data.js")
    ap.add_argument("--last", type=int, default=None, help="最後の何日分だけを書き出すか")
    args = ap.parse_args()
    paths = sorted(args.src.glob("life_seed*.json"))
    if not paths:
        raise SystemExit(f"{args.src} に life_seed*.json がありません。")
    runs = [convert(p, args.last) for p in paths]
    args.out.write_text("window.HAKONIWA = " + json.dumps({"runs": runs}, ensure_ascii=False, separators=(",", ":")) + ";\n",
                        encoding="utf-8")
    for r in runs:
        print(f"{r['label']}: {r['days'][0]['day']}〜{r['days'][-1]['day']}日目")
    print(f"→ {args.out}（{args.out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
