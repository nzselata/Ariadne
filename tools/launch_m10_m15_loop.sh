#!/usr/bin/env bash
# Stage 4-5 of the M10-M15 fresh start: init a clean work dir and launch the six-set loop.
#
# Waits for tools/build_m10_m15_clone.sh to finish, VERIFIES its artifacts, then inits and launches.
# Every guard below exists because the failure it catches would waste the night silently.
set -u
cd "/c/Users/Nadav/Documents/Magic AI" || exit 1
PY=.venv/Scripts/python.exe
WORK=data/az/p5
RUN=p5pilot
CLONE=checkpoints/clone/forge_clone_m10m15
VALUE=checkpoints/value/forgevf_m10m15
mkdir -p logs/p5

for i in $(seq 1 360); do                      # up to 6 h
  grep -q "STAGE 2-3 DONE" logs/clone_build/driver.log 2>/dev/null && break
  sleep 60
done
grep -q "STAGE 2-3 DONE" logs/clone_build/driver.log 2>/dev/null || {
  echo "$(date +%H:%M:%S) clone build never finished -- NOT launching"; exit 1; }

# --- verify the artifacts rather than assume the stage that wrote them succeeded ---
for f in "$CLONE.pt" "$CLONE.bin" "$VALUE.pt" "$VALUE.bin"; do
  [ -s "$f" ] || { echo "$(date +%H:%M:%S) MISSING/EMPTY $f -- NOT launching"; exit 1; }
done
echo "$(date +%H:%M:%S) artifacts present:"
ls -l "$CLONE.pt" "$CLONE.bin" "$VALUE.pt" "$VALUE.bin" | awk '{printf "    %s %.1f MB\n", $NF, $5/1048576}'

# --- a FRESH work dir. --init refuses to overwrite one that already has a drafter. ---
if [ -e "$WORK/drafter.pt" ]; then
  echo "$(date +%H:%M:%S) $WORK already initialised -- reusing (a relaunch, not a restart)"
else
  echo "$(date +%H:%M:%S) === init $WORK from the warm start ==="
  $PY tools/phase4_loop.py --work "$WORK" --init --generations 0 \
      --pilot-run "$RUN" --pilot-init "$CLONE.pt" \
      --solver-value "$VALUE.bin" > logs/p5/init.log 2>&1
  rc=$?
  echo "  init exit $rc"
  [ "$rc" -eq 0 ] || { tail -20 logs/p5/init.log; exit 1; }
  [ -s "$WORK/drafter_cur.bin" ] || { echo "  init produced no drafter_cur.bin -- NOT launching"; exit 1; }
fi

# --- launch. A NEW pilot run (p5pilot): writing into p4pilot would mix the retired run's
# --- generations with this one's, and a smoke did exactly that earlier tonight.
echo "$(date +%H:%M:%S) === launching the six-set loop ==="
$PY tools/phase4_loop.py --work "$WORK" --generations 100 \
    --pilot-run "$RUN" --pilot-init "$CLONE.pt" \
    --solver-value "$VALUE.bin" --no-solver-refit \
    >> logs/p5/loop.out 2>&1
echo "$(date +%H:%M:%S) LOOP EXITED rc=$?"
