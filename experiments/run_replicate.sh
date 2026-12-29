#!/usr/bin/env bash
# 追試（生活あり／なし × 新しい6組 = 12本）を1日ずつそろえて進める。4本ずつ並べて計算する。
# 1日終わるごとに共有フォルダへ書き出し、Discordに1通送る。止まっても同じコマンドで続きから。
#   DAYS=30 bash experiments/run_replicate.sh
set -u
cd "$(dirname "$0")/.."
SET=life_rep
SHARE=/mnt/project-files/$SET
DAYS=${DAYS:-30}
exec 9>/tmp/kokodeusu-life.lock
flock -n 9 || { echo "すでに動いています"; exit 0; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

runs=()
for s in 2 3 4 5 6 7; do for c in life nolife; do runs+=("$c $s"); done; done
for r in "${runs[@]}"; do
  n=${r/ /_seed}; d=results/$SET/$n
  mkdir -p "$d"
  if [ ! -f "$d/state.pkl" ] && [ -f "$SHARE/state/$n/state.pkl" ]; then
    cp "$SHARE/state/$n/state.pkl" "$d/state.pkl"
  fi
done

one() {   # 条件 組 何日目まで
  python experiments/life_days.py --set "$SET" --cond "$1" --seed "$2" --days "$3" \
    >>"results/$SET/$1_seed$2/run.log" 2>&1 9>&-
}
export -f one; export SET
for ((d = 1; d <= DAYS; d++)); do
  # すでに終わっている日は飛ばす
  todo=()
  for r in "${runs[@]}"; do
    n=$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "results/$SET/${r/ /_seed}/days.json" 2>/dev/null || echo 0)
    [ "$n" -ge "$d" ] || todo+=("$r")
  done
  [ ${#todo[@]} -eq 0 ] && continue
  printf '%s\n' "${todo[@]}" | xargs -P 4 -L 1 bash -c "one \$0 \$1 $d" || { echo "$d日目で失敗"; exit 1; }
  python experiments/export_life.py --set "$SET" 2>&1 | tee -a "results/$SET/export.log"
  python experiments/notify_discord.py --dir "$SHARE" --once --title "追試 " 2>&1 | tee -a "results/$SET/notify.log"
  echo "$(date -u +%H:%M) $d日目 完了"
done
