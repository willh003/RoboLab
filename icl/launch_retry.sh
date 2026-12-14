#!/usr/bin/env bash
# Run an Isaac Sim job with a startup watchdog and crash restarts.
# - Startup: Isaac startup at >=256 envs sometimes crashes (malloc) or hangs at "Starting the simulation". The job must
#   print STARTED once its first step ran. If it has not within START_TIMEOUT seconds, or dies before that, kill it and
#   retry (up to TRIES consecutive startup failures).
# - Crashes after startup (e.g. PhysX "illegal memory access" after a physics blowup): if MAX_CRASHES > 0, relaunch the
#   same command; the job must resume from its own checkpoint (icl/dsrl.py does). Exit 0 ends the loop.
# - Hangs after startup (seen: after a PhysX CUDA error the process spun at 100% CPU for hours without exiting): if the
#   log has not been written for HANG_TIMEOUT seconds, kill -9 the job and count it as a crash.
# Usage (run detached):
#   setsid nohup icl/launch_retry.sh <log> <cmd...> > /dev/null 2>&1 < /dev/null &
log=$1; shift
START_TIMEOUT=${START_TIMEOUT:-300}
TRIES=${TRIES:-5}
MAX_CRASHES=${MAX_CRASHES:-0}
HANG_TIMEOUT=${HANG_TIMEOUT:-900}
export OMNI_KIT_ACCEPT_EULA=YES
fails=0
crashes=0
while true; do
  echo "=== launch (startup failures $fails, crashes $crashes) $(date) : $*" >> "$log"
  nice -n 10 "$@" >> "$log" 2>&1 &
  pid=$!
  started=0
  for _ in $(seq 1 "$START_TIMEOUT"); do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    if tail -n 50 "$log" | grep -q '^STARTED'; then started=1; break; fi
    sleep 1
  done
  if [ "$started" = 1 ]; then
    fails=0
    hung=0
    while kill -0 "$pid" 2>/dev/null; do
      if [ $(( $(date +%s) - $(stat -c %Y "$log") )) -gt "$HANG_TIMEOUT" ]; then
        hung=1; kill -9 "$pid" 2>/dev/null; break
      fi
      sleep 10
    done
    wait "$pid"; rc=$?
    if [ "$hung" = 1 ]; then rc=124; echo "=== hung (log silent > ${HANG_TIMEOUT}s), killed" >> "$log"; fi
    echo "=== exit $rc $(date)" >> "$log"
    if [ "$rc" = 0 ]; then exit 0; fi
    crashes=$((crashes + 1))
    if [ "$crashes" -gt "$MAX_CRASHES" ]; then echo "=== giving up after $crashes crashes" >> "$log"; exit "$rc"; fi
    echo "=== crash $crashes/$MAX_CRASHES, relaunching (job resumes from its checkpoint)" >> "$log"
    sleep 10
    continue
  fi
  kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  fails=$((fails + 1))
  echo "=== startup failed ($fails/$TRIES)" >> "$log"
  if [ "$fails" -ge "$TRIES" ]; then echo "=== giving up after $TRIES startup failures" >> "$log"; exit 1; fi
  sleep 5
done
