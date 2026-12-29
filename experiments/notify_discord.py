"""長期実験（life_days.py）の経過を Discord に知らせる。

4組すべてが同じ日を終えるたびに、その日のまとめを1通送る。
送り先は環境変数 DISCORD_WEBHOOK_URL（Discord のチャンネル設定 → 連携サービス → ウェブフック）。
送った日は results/life/notified.json に記録し、同じ日を二重に送らない。

    python experiments/notify_discord.py          # 待ち続けて、日が進むたびに送る
    python experiments/notify_discord.py --test   # 試しに1通だけ送る
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "life"
LAB = {"life": "生活あり", "nolife": "生活なし"}


def send(text: str) -> None:
    url = os.environ["DISCORD_WEBHOOK_URL"]
    req = urllib.request.Request(url, data=json.dumps({"content": text[:1990]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "kokodeusu-notify"})
    urllib.request.urlopen(req, timeout=20).read()


def load() -> dict[str, list[dict]]:
    """results/life/*/days.json か、箱庭用の書き出し（/mnt/project-files/life/*.json）を読む。"""
    runs = {}
    for p in sorted(DIR.glob("*_seed*/days.json")):
        try:
            runs[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    for p in sorted(DIR.glob("*_seed*.json")):
        try:
            runs[p.stem] = json.loads(p.read_text(encoding="utf-8"))["days"]
        except (json.JSONDecodeError, KeyError):
            pass
    return runs


def summary(runs: dict[str, list[dict]], d: int, title: str = "") -> str:
    lines = [f"**{title}{d}日目が終わりました**（4体：ノヴァ・ニア・シェエ・ネオ）"]
    ex = None
    for name, days in runs.items():
        m = days[d - 1]
        cond, seed = name.split("_seed")
        e = m.get("emotion_gap")
        exp = m.get("experiment_ok")
        lines.append(
            f"・{LAB[cond]} {int(seed) + 1}組目：文らしさ {m['grammar']:.0%}、接続語 {m['connective']:.0%}（{len(m['conn_kinds'])}種）、"
            f"伝わった {m['understood']:.2f}、噛み合い {m['mesh'] - m['mesh_chance']:+.2f}"
            + (f"、気持ちと言葉の一致 {e:+.2f}" if e is not None else "")
            + (f"、実験の成功 {exp:.0%}" if exp is not None else ""))
        if cond == "life" and ex is None and m.get("examples"):
            ex = m["examples"][-1]
            rf = next((v[0] for v in m.get("reflections", {}).values() if v and v[0][1]), None)
    if ex:
        lines.append(f"今日のひと言：{ex}")
        if rf:
            lines.append(f"夜の思い返し：「{rf[0]}」→ {rf[1]}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--dir", default=None, help="記録の場所（既定 results/life）")
    ap.add_argument("--title", default="", help="見出しの前につける実験名")
    ap.add_argument("--once", action="store_true", help="まだ送っていない日を送ったら終わる")
    args = ap.parse_args()
    global DIR
    if args.dir:
        DIR = Path(args.dir)
    if args.test:
        runs = load()
        done = min((len(v) for v in runs.values()), default=0)
        send("テスト通知です。人工脳4体の長期実験（人間に近い生活あり／なし）の経過を、ここに毎日送ります。\n"
             + (summary(runs, done) if done else "まだ1日目を計算中です。"))
        print("送信しました")
        return
    rec = DIR / "notified.json"
    sent = json.loads(rec.read_text()) if rec.exists() else []
    while True:
        runs = load()
        if runs:
            done = min(len(v) for v in runs.values())
            for d in range(1, done + 1):
                if d not in sent:
                    try:
                        send(summary(runs, d, args.title))
                        sent.append(d)
                        rec.write_text(json.dumps(sent))
                    except Exception as e:  # noqa: BLE001
                        print("送信に失敗:", e, flush=True)
                        break
        if args.once:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
