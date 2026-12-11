#!/usr/bin/env bash
# One policy-server session: start ONE server through its loopback launcher, wait until
# it listens, record `ss -ltnp` for its port, run the client commands, then stop the server this script started.
#
#   bash bridge/scripts/server_session.sh <name> <port> <server_mib> <launcher> [-- <client command> [;; <client command> ...]]
#
#   name        log names: $DATA_ROOT/logs/<name>_server.log, <name>_client<i>.log, ss_<name>.txt
#   port        the port the launcher is given (its first argument)
#   server_mib  GPU memory the server needs; it starts only if nvidia-smi shows server_mib + 2048 MiB free
#   launcher    bridge/policies/servers/serve_*.sh
#   clients     commands run one after the other while the server listens, separated by ";;" (each its own log)
#
# The session stops the server it started (its process group) at the end, also after a failed client.
# Never touches a process it did not start. Usage example:
#   bash bridge/scripts/server_session.sh openvla_bridge 8003 16000 bridge/policies/servers/serve_openvla_7b.sh -- \
#     env CUDA_VISIBLE_DEVICES= $DATA_ROOT/envs/openvla/bin/python -m bridge.scripts.openvla_bridge_infer --port 8003 ...
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../env.sh"
cd "$PROJECT_ROOT"
NAME=$1; PORT=$2; NEED=$3; LAUNCHER=$4; shift 4
[[ "${1:-}" == "--" ]] && shift
LOGS="$DATA_ROOT/logs"
header() {  # <log> <command...>
  { echo "# $(date -Is) host=$(hostname) cwd=$PWD"; echo "# cmd: ${*:2}";
    echo "# git: $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"; } > "$1"
}
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_ID:-0}" | head -1)
echo "# $(date -Is) session $NAME: GPU free ${free_mib} MiB, server needs ${NEED} + 2048 MiB"
if (( free_mib < NEED + 2048 )); then
  echo "# not started: does not fit with the 2 GB margin"; exit 3
fi
SLOG="$LOGS/${NAME}_server.log"
header "$SLOG" bash "$LAUNCHER" "$PORT"
setsid bash "$LAUNCHER" "$PORT" >> "$SLOG" 2>&1 &
SPID=$!
stop_server() {
  # the launcher execs the server, so SPID is the server; setsid made it the leader of its own process group.
  # Signal the group only if that is verified (never this script's own group), else the pid alone.
  if kill -0 "$SPID" 2>/dev/null; then
    local pg target; pg=$(ps -o pgid= -p "$SPID" | tr -d ' ')
    if [[ "$pg" == "$SPID" ]]; then target="-$SPID"; else target="$SPID"; fi
    echo "# $(date -Is) stopping server pid $SPID (signal target $target)"
    kill -TERM -- "$target" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    kill -0 "$SPID" 2>/dev/null && kill -KILL -- "$target" 2>/dev/null
  fi
  echo "# $(date -Is) server stopped" | tee -a "$SLOG"
}
trap stop_server EXIT
trap 'exit 143' TERM INT
echo "# $(date -Is) server pid $SPID, log $SLOG; waiting for port $PORT"
for _ in $(seq 1 1800); do
  if ! kill -0 "$SPID" 2>/dev/null; then echo "# server exited before listening (see $SLOG)"; exit 4; fi
  ss -ltnH "sport = :$PORT" | grep -q . && break
  sleep 1
done
if ! ss -ltnH "sport = :$PORT" | grep -q .; then echo "# port $PORT not listening after 1800 s"; exit 5; fi
SS="$LOGS/ss_${NAME}.txt"
{ echo "# $(date -Is) ss -ltnp while the $NAME server (pid $SPID, launcher $LAUNCHER) listened on port $PORT";
  echo "\$ ss -ltnp 'sport = :$PORT'"; ss -ltnp "sport = :$PORT";
  echo "# GPU memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader -i "${GPU_ID:-0}")"; } > "$SS"
cat "$SS"
rc=0; i=0; cmd=()
run_client() {
  (( ${#cmd[@]} == 0 )) && return 0
  i=$((i + 1)); local CLOG="$LOGS/${NAME}_client${i}.log"
  header "$CLOG" "${cmd[@]}"
  echo "# $(date -Is) client $i: ${cmd[*]} (log $CLOG)"
  taskset -c "$BRIDGE_CPUS" "${cmd[@]}" >> "$CLOG" 2>&1; local r=$?
  echo "# $(date -Is) client $i exit $r" | tee -a "$CLOG"
  (( r != 0 )) && rc=$r
  cmd=()
}
for a in "$@"; do
  if [[ "$a" == ";;" ]]; then run_client; else cmd+=("$a"); fi
done
run_client
exit $rc
