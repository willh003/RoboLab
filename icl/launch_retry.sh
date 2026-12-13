#!/usr/bin/env bash
# Run an Isaac Sim job with a startup watchdog: Isaac startup at >=256 envs sometimes crashes (malloc) or hangs at
# "Starting the simulation". The job must print STARTED once its first step ran. If it has not within START_TIMEOUT
# seconds, or dies before that, kill it and retry (up to TRIES times). Usage (run detached):
#   setsid nohup icl/launch_retry.sh <log> <cmd...> > /dev/null 2>&1 < /dev/null &
log=$1; shift
START_TIMEOUT=${START_TIMEOUT:-300}
TRIES=${TRIES:-5}
export OMNI_KIT_ACCEPT_EULA=YES
for try in $(seq 1 "$TRIES"); do
  echo "=== try $try $(date) : $*" >> "$log"
  nice -n 10 "$@" >> "$log" 2>&1 &
  pid=$!
  started=0
  for _ in $(seq 1 "$START_TIMEOUT"); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    if tail -n 50 "$log" | grep -q '^STARTED'; then started=1; break; fi
    sleep 1
  done
  if [ "$started" = 1 ]; then
    wait "$pid"; rc=$?
    echo "=== exit $rc $(date)" >> "$log"
    exit $rc
  fi
  kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "=== startup failed (try $try), retrying" >> "$log"
  sleep 5
done
echo "=== giving up after $TRIES tries" >> "$log"
exit 1
