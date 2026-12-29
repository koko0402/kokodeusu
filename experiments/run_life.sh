#!/usr/bin/env bash
# 長期実験（4組）・記録の書き出し・Discord通知をまとめて動かす。
# 止まっても、もう一度実行すれば最後に保存した日の続きから再開する。二重には起動しない。
#   DAYS=60 bash experiments/run_life.sh
set -u
cd "$(dirname "$0")/.."
SHARE=/mnt/project-files/life
DAYS=${DAYS:-60}
exec 9>/tmp/kokodeusu-life.lock
flock -n 9 || { echo "すでに動いています"; exit 0; }
# 4組を4コアで並べるので、1組1スレッドにする
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trap 'kill $(jobs -p) 2>/dev/null' EXIT

sims=()
for c in life nolife; do
  for s in 0 1; do
    d=results/life/${c}_seed$s
    mkdir -p "$d"
    [ -f "$d/state.pkl" ] || cp "$SHARE/state/${c}_seed$s/state.pkl" "$d/state.pkl"
    python experiments/life_days.py --cond $c --seed $s --days "$DAYS" >>"$d/run.log" 2>&1 9>&- &
    sims+=($!)
  done
done
python experiments/export_life.py --loop >>results/life/export.log 2>&1 9>&- &
python experiments/notify_discord.py --dir "$SHARE" >>results/life/notify.log 2>&1 9>&- &

wait "${sims[@]}"
python experiments/export_life.py
sleep 150   # 最後の日の通知を待つ
