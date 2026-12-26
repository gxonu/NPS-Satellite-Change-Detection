#!/usr/bin/env bash
# T4 서버 안에서 실행된다. PLAN 순서대로 학습하고, 죽으면 last.pt 에서 최대 3번 이어서 한다.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
PY="${PYBIN:-python}"; DEVICE="${DEVICE:-cuda:0}"
export NPS_TIMM_DIR="$PWD/timm" OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=data/processed
COMMON=(--device "$DEVICE" --workers "${WORKERS:-6}" --root $P/trainset_v4.zip)
if [[ -f $P/valset_v4.zip ]]; then COMMON+=(--root $P/valset_v4.zip --val-every 2 --keep-every 5); else COMMON+=(--no-val --keep-every 5); fi
read -ra EXTRA_ARGS <<< "${EXTRA:-}"
mkdir -p runs; rm -f runs/ALL_DONE runs/FAILED
if [[ "${1:-}" == bench ]]; then
  for M in m1 m0; do
    echo "== 속도 측정 $M"
    "$PY" src/train.py --preset $M --pretrained "${COMMON[@]}" --no-val --steps 60 --out runs/bench_$M ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || exit 1
  done
  exit 0
fi
for ITEM in $PLAN; do
  M="${ITEM%%[:@]*}"; OUT=runs/$M; ARGS=(--preset "$M" --out "$OUT" --resume)
  [[ "$ITEM" == *@* ]] && ARGS+=(--epochs "${ITEM#*@}")
  [[ "$ITEM" == *:* ]] && ARGS+=(--hours "${ITEM#*:}")
  case $M in m2) ARGS+=(--init runs/m1/best.pt);; m5) ARGS+=(--init runs/m0/best.pt);; *) ARGS+=(--pretrained);; esac
  [[ -f $OUT/DONE ]] && continue
  mkdir -p "$OUT"
  for TRY in 1 2 3; do
    echo "== $(TZ=Asia/Seoul date '+%F %T KST') $M 시도 $TRY"
    "$PY" src/train.py "${ARGS[@]}" "${COMMON[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} && touch "$OUT/DONE" && break
    sleep 10
  done
  [[ -f $OUT/DONE ]] || { echo "$M 실패" | tee runs/FAILED; exit 1; }
done
touch runs/ALL_DONE
echo "== 전체 완료"
