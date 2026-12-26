#!/usr/bin/env bash
# 데이터가 있는 컴퓨터에서 실행. bash go.sh all  = 접속확인 -> 전송+설치 -> 속도측정 -> 학습시작 -> 결과 회수 반복
# 개별 실행: check | push | bench | start | status | pull | watch
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"
ENVF="${ENVF:-$HERE/server.env}"; source "$ENVF"
[[ -n "${HOST:-}" ]] || { echo "HOST 가 비어 있습니다: $ENVF"; exit 1; }
[[ "$REGION" == kr || "$REGION" == overseas ]] || { echo "REGION 은 kr 또는 overseas 여야 합니다: $ENVF"; exit 1; }
if [[ ! -f "$PEM" ]]; then      # 받은 이름 그대로 둬도 되게: 폴더에서 가장 최근 pem 을 쓴다
  PEM="$(ls -t "$(dirname "$PEM")"/*.pem 2>/dev/null | head -1 || true)"
fi
[[ -f "$PEM" ]] || { echo "PEM 이 없습니다: $PEM"; exit 1; }
chmod 400 "$PEM"
STAGE="$HERE/stage/$REGION"; R="${R:-/root/nps}"; OUT="${OUT:-$ROOT/experiments/e100_t4_$REGION}"
SSHO=(-i "$PEM" -p "$PORT" -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$(dirname "$PEM")/known_hosts"
      -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
on() { ssh "${SSHO[@]}" "$SSH_USER@$HOST" "$@"; }
sync_() { rsync -rLt --partial -e "ssh $(printf '%q ' "${SSHO[@]}")" "$@"; }

check() {
  for i in $(seq 20); do on true 2>/dev/null && break; [[ $i == 20 ]] && { on true; exit 1; }; sleep 10; done
  on 'nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /root | tail -1'
}
push() {
  on 'export DEBIAN_FRONTEND=noninteractive; apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq rsync python3-venv >/dev/null; mkdir -p '"$R"
  sync_ "$STAGE/requirements.txt" "$SSH_USER@$HOST:$R/"
  on "cd $R && { [[ -d .venv ]] || python3 -m venv .venv; } && .venv/bin/pip install -q -r requirements.txt" & local PIP=$!
  sync_ --exclude __pycache__ --info=progress2 "$STAGE/" "$SSH_USER@$HOST:$R/" || { kill $PIP 2>/dev/null; exit 1; }
  wait $PIP
  on "cd $R && .venv/bin/python -c 'import torch,timm,shapely; print(torch.__version__, torch.cuda.get_device_name(0)); x=torch.ones(8,8,device=\"cuda\"); print((x@x).sum().item())'"
}
bench() { on "cd $R && bash remote_run.sh bench"; }
start() {
  on "cd $R && mkdir -p runs && if [[ -f runs/pid ]] && kill -0 \$(cat runs/pid) 2>/dev/null; then echo '이미 학습 중'; else PLAN='$PLAN' setsid nohup bash remote_run.sh >> runs/train.log 2>&1 < /dev/null & echo \$! > $R/runs/pid; sleep 1; echo 학습 시작; fi"
}
status() { on "tail -n 8 $R/runs/train.log | cut -c1-400; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; ls $R/runs"; }
pull() { mkdir -p "$OUT"; sync_ --partial-dir=.rsync-partial --exclude '*.tmp' "$SSH_USER@$HOST:$R/runs/" "$OUT/"; }
watch() {     # 5분마다 회수. 크레딧이 바닥나면 서버와 데이터가 사라지므로 학습 내내 돌린다
  local miss=0
  while true; do
    if pull; then miss=0; else miss=$((miss + 1)); echo "회수 실패 $miss"; [[ $miss -ge 6 ]] && { echo "서버에 30분째 접속되지 않습니다"; exit 1; }; fi
    [[ -f "$OUT/FAILED" ]] && { cat "$OUT/FAILED"; tail -n 20 "$OUT/train.log"; exit 1; }
    [[ -f "$OUT/ALL_DONE" ]] && { pull; echo "학습 완료, 회수 완료 -> $OUT  이제 콘솔에서 서버를 반환하세요"; exit 0; }
    sleep 300
  done
}
case "${1:-}" in
  all) time check; time push; time bench; start; sleep 60; status; watch;;
  check|push|bench|start|status|pull|watch) "$1";;
  *) sed -n 2,3p "$0"; exit 1;;
esac
