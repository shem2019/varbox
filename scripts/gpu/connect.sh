#!/usr/bin/env bash
# Connect this GPU machine to the VAR Box dashboard: install everything, then keep the worker running.
#
#   [ -d ~/work/varbox ] || git clone -q https://github.com/shem2019/varbox.git ~/work/varbox
#   cd ~/work/varbox && git pull -q && VARBOX_WORKER_TOKEN=... bash scripts/gpu/connect.sh
#
# Run the same command again at any time: it stops what an earlier attempt left running and picks
# up where that one stopped. The work runs detached from the terminal, so a dropped SSH connection
# does not stop it. Everything is logged to ~/work/worker.log.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$(dirname "$REPO")"
LOG="$WORK/worker.log"
PIDFILE="$WORK/worker.pid"
TOKEN_FILE="$WORK/.worker-token"
SERVER_FILE="$WORK/.worker-server"

if [ "${1:-}" = "--detached" ]; then
  # Restart the worker if it ever exits; the dashboard shows it offline in the meantime.
  bash "$REPO/scripts/gpu/setup.sh"
  # shellcheck disable=SC1091
  source "$WORK/env.sh"
  while true; do
    python -m boxing_analytics.mesh4d.worker serve || true
    echo "worker stopped; restarting in 15 s"
    sleep 15
  done
fi

mkdir -p "$WORK"
if [ -n "${VARBOX_WORKER_TOKEN:-}" ]; then
  (umask 077 && printf '%s\n' "$VARBOX_WORKER_TOKEN" > "$TOKEN_FILE")
elif [ -s "$TOKEN_FILE" ]; then
  VARBOX_WORKER_TOKEN="$(cat "$TOKEN_FILE")"
else
  echo "Set VARBOX_WORKER_TOKEN (copy the command from the dashboard's GPU page)." >&2
  exit 2
fi
export VARBOX_WORKER_TOKEN
if [ -n "${VARBOX_SERVER:-}" ]; then
  printf '%s\n' "$VARBOX_SERVER" > "$SERVER_FILE"
elif [ -s "$SERVER_FILE" ]; then
  VARBOX_SERVER="$(cat "$SERVER_FILE")"
fi
export VARBOX_SERVER="${VARBOX_SERVER:-https://varbox.guestpassvms.com}"

if [ -z "${HF_TOKEN:-}" ] && [ ! -s "$HOME/.cache/huggingface/token" ]; then
  read -rsp "Hugging Face token: " HF_TOKEN && echo
fi
export HF_TOKEN="${HF_TOKEN:-}"

# Stop anything an earlier attempt left behind: this script's last run, a worker started by hand,
# a setup.sh still in progress, and an apt hook waiting on service restarts.
if [ -s "$PIDFILE" ]; then kill -- -"$(cat "$PIDFILE")" 2>/dev/null || true; fi
pkill -f "scripts/gpu/connect.sh --detached" 2>/dev/null || true
pkill -f "boxing_analytics.mesh4d.worker serve" 2>/dev/null || true
pkill -f "scripts/gpu/setup.sh" 2>/dev/null || true
sudo -n pkill -x needrestart 2>/dev/null || pkill -x needrestart 2>/dev/null || true

: > "$LOG"
setsid nohup bash "$0" --detached >> "$LOG" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PIDFILE"
echo "Installing and connecting (about 25 minutes on a fresh machine; a re-run takes a few)."
echo "Closing this window is safe. Follow progress later with: tail -f $LOG"

shown=0
while kill -0 "$pid" 2>/dev/null; do
  total=$(wc -l < "$LOG")
  [ "$total" -gt "$shown" ] && sed -n "$((shown + 1)),${total}p" "$LOG" && shown=$total
  if grep -q "^worker .* serving " "$LOG"; then
    sleep 8  # the first job claim shows whether the dashboard accepts the token
    if grep -q "dashboard unreachable" "$LOG"; then
      sed -n "$((shown + 1)),\$p" "$LOG"
      echo "The worker is running but the dashboard refused it. Check the worker token." >&2
      exit 1
    fi
    echo
    echo "Connected. The GPU appears on the dashboard's GPU page within a minute."
    exit 0
  fi
  sleep 3
done
sed -n "$((shown + 1)),\$p" "$LOG"
echo "Setup stopped before the worker started. Fix the error above, then run the same command again." >&2
exit 1
