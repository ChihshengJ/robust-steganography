#!/usr/bin/env bash
# Train the fine-tuned transformer detector (ModernBERT-large, phase2c_transformer)
# on a Runpod GPU pod, and bring its predictions back. The job first scores
# GPT-2 perplexity (phase2b_perplexity), which is pulled back too.
#
# The pod: any 80 GB GPU on a host with CUDA >= 12.8 (torch 2.9 from uv.lock
# bundles CUDA 12.8), a Runpod PyTorch image, SSH on (startSsh, 22/tcp), about
# 60 GB container disk. Take HOST and PORT from the pod's direct-TCP SSH line
# ("ssh root@HOST -p PORT").
#
# Stages (run in order; each is safe to repeat):
#   push   copy the code, uv.lock, the detection texts and the LR corpus (tar)
#   setup  install uv and the locked environment on the pod
#   run    start training in the background on the pod (survives disconnects)
#   status show the end of the training log
#   pull   copy transformer_{system}{,_predictions}.json(l), perplexity.jsonl
#          and the log back
#   watch  wait for training to end, pull, then remove the pod (unattended runs)
#
# Unattended: training has a TIME_LIMIT (default 6h). An hour after it ends
# the pod stops itself (GPU billing ends, the /workspace volume is kept), so a
# pod nobody pulled from does not keep billing. `watch` pulls before that and
# removes the pod when training succeeded; keep the Mac awake for it:
#   scripts/runpod_transformer.sh HOST PORT run && caffeinate -is scripts/runpod_transformer.sh HOST PORT watch
# Both call the Runpod API with the pod's own key (logs/pod.sh); `setup` checks it.
#
# Usage:
#   scripts/runpod_transformer.sh HOST PORT push
#   scripts/runpod_transformer.sh HOST PORT setup
#   scripts/runpod_transformer.sh HOST PORT run          # extra args go to the script
#   scripts/runpod_transformer.sh HOST PORT status
#   scripts/runpod_transformer.sh HOST PORT pull
#   scripts/runpod_transformer.sh HOST PORT watch
set -euo pipefail

HOST=${1:?HOST}
PORT=${2:?PORT}
STAGE=${3:?stage: push|setup|run|status|pull|watch}
shift 3

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REMOTE=/workspace/robust-steganography
SSH_OPTS=(-p "$PORT" -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
ssh_pod() { ssh "${SSH_OPTS[@]}" "root@$HOST" "$@"; }
OUT=data/experiments/phase2_metrics/detection/stegoanalysis
PPL=data/experiments/phase2_metrics/detection/perplexity.jsonl
TIME_LIMIT=${TIME_LIMIT:-6h}
# Runpod writes the pod's variables (RUNPOD_POD_ID, the pod-scoped
# RUNPOD_API_KEY) here; SSH sessions do not inherit them.
POD_ENV='[ -f /etc/rp_environment ] && . /etc/rp_environment'

case "$STAGE" in
  push)
    # tar over ssh: macOS ships openrsync, and the pod image may lack rsync.
    # --no-same-owner: root on the pod may not chown on this volume.
    cd "$ROOT"
    COPYFILE_DISABLE=1 tar czf - --exclude '__pycache__' --exclude '*.bak*' \
      pyproject.toml uv.lock .python-version README.md src experiments \
      data/experiments/phase1_texts/detection \
      data/litreview/references |
      ssh_pod "mkdir -p $REMOTE && tar xzf - --no-same-owner -C $REMOTE && du -sh $REMOTE"
    ;;
  setup)
    ssh_pod "set -e
      command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH=\$HOME/.local/bin:\$PATH
      cd $REMOTE && uv sync --frozen
      uv run python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))'
      mkdir -p $REMOTE/logs"
    # logs/pod.sh: look up, stop or terminate this pod through the Runpod API
    # with the pod's own key. runpodctl is not used: its config step also
    # syncs account SSH keys, which the pod-scoped key may not do.
    ssh_pod "cat > $REMOTE/logs/pod.sh" <<'EOF'
[ -f /etc/rp_environment ] && . /etc/rp_environment
id=${RUNPOD_POD_ID:?RUNPOD_POD_ID missing}
case $1 in
  check) q="query { pod(input: {podId: \\\"$id\\\"}) { id desiredStatus } }" ;;
  stop) q="mutation { podStop(input: {podId: \\\"$id\\\"}) { id desiredStatus } }" ;;
  terminate) q="mutation { podTerminate(input: {podId: \\\"$id\\\"}) }" ;;
  *) echo "usage: pod.sh check|stop|terminate" >&2; exit 2 ;;
esac
out=$(curl -sS -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY:?RUNPOD_API_KEY missing}" \
  -H 'Content-Type: application/json' -d "{\"query\": \"$q\"}")
echo "$out"
case $out in '' | *'"errors"'*) exit 1 ;; esac
EOF
    ssh_pod "bash $REMOTE/logs/pod.sh check"
    ;;
  run)
    # The job runs detached (setsid nohup), so it survives a dropped SSH
    # session. After training: its exit code in logs/transformer.exit, then
    # the pod stops itself an hour later unless `watch` removed it first.
    # A previous job (training, or waiting to stop the pod) is ended first.
    ssh_pod "pkill -f '[b]ash logs/job.sh'; pkill -f '[p]hase2c_transformer'; true"
    ssh_pod "mkdir -p $REMOTE/logs && cat > $REMOTE/logs/job.sh" <<EOF
$POD_ENV
export PATH=\$HOME/.local/bin:\$PATH HF_HOME=/workspace/hf
# The Runpod image turns on hf_transfer, which the locked environment lacks.
export HF_HUB_ENABLE_HF_TRANSFER=0
cd $REMOTE
rm -f logs/transformer.exit
# GPT-2 perplexity first (minutes on the GPU; slow and imprecise on MPS).
timeout $TIME_LIMIT bash -c 'uv run python -m experiments.phase2_metrics.phase2b_perplexity \\
  --systems story,litreview && uv run python -m experiments.phase2_metrics.phase2c_transformer \\
  --systems story,litreview $*' > logs/transformer.log 2>&1 < /dev/null
echo \$? > logs/transformer.exit
sleep 1h
bash logs/pod.sh stop
EOF
    ssh_pod "cd $REMOTE && (setsid nohup bash logs/job.sh > logs/job.log 2>&1 < /dev/null &)
      echo started; sleep 10; tail -3 logs/transformer.log"
    ;;
  status)
    ssh_pod "cd $REMOTE && tr '\r' '\n' < logs/transformer.log | grep -v '^\s*$' | tail -${LINES_SHOWN:-15}; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
    ;;
  pull)
    mkdir -p "$ROOT/$OUT" "$ROOT/data/experiments/logs/payload_grid/analyze"
    # Whatever exists, so a failed run still brings its log back.
    ssh_pod "cd $REMOTE && tar czf - \$(ls -d $OUT/transformer_* $PPL logs/transformer.log 2>/dev/null)" |
      tar xzf - -C "$ROOT"
    mv "$ROOT/logs/transformer.log" \
      "$ROOT/data/experiments/logs/payload_grid/analyze/transformer_runpod.log"
    rmdir "$ROOT/logs" 2>/dev/null || true
    ls -la "$ROOT/$OUT"/transformer_* || true
    ;;
  watch)
    # Polls every 5 minutes; SSH failures are retried.
    while ! code=$(ssh_pod "cat $REMOTE/logs/transformer.exit" 2>/dev/null); do
      echo "$(date +%H:%M) training"
      sleep 300
    done
    echo "$(date +%H:%M) training exited with code $code"
    "$0" "$HOST" "$PORT" pull
    n=$(ssh_pod "ls $REMOTE/$OUT/transformer_* 2>/dev/null | wc -l")
    if [ "$code" = 0 ] && [ "$n" -ge 4 ]; then
      if ssh_pod "bash $REMOTE/logs/pod.sh terminate"; then
        echo "$(date +%H:%M) pod removed"
      else
        echo "$(date +%H:%M) removing failed; the pod stops itself an hour after training ended"
      fi
    else
      echo "not removing the pod (exit $code, $n output files); it stops itself an hour after training ended"
      exit 1
    fi
    ;;
  *)
    echo "unknown stage $STAGE" >&2
    exit 2
    ;;
esac
