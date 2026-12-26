#!/usr/bin/env bash
# Stage 2-3 of the M10-M15 fresh start: the solver's VALUE head and the pilot CLONE, from the
# Forge-vs-Forge corpora that tools/collect_clone_m10_m15.sh collects.
#
# Deliberately stops after these two. They are the long GPU stages and can run unattended; the
# assembly that follows (phase4_loop --init, then launching the loop) is checked by hand, because a
# silently-wrong init is the kind of thing that wastes a whole run. See docs/m10_m15_fresh_start.md.
#
# WAITS for the collection to finish rather than assuming it has -- the driver writes ALL DONE.
set -u
cd "/c/Users/Nadav/Documents/Magic AI" || exit 1
PY=.venv/Scripts/python.exe
mkdir -p logs/clone_build checkpoints/value checkpoints/clone

# ---- wait for the 18 collection chunks ------------------------------------------------------
for i in $(seq 1 240); do                       # up to 4 h, polled once a minute
  if grep -q "ALL DONE" logs/clone_collect/driver.log 2>/dev/null; then break; fi
  sleep 60
done
if ! grep -q "ALL DONE" logs/clone_collect/driver.log 2>/dev/null; then
  echo "$(date +%H:%M:%S) collection did not finish; NOT training" ; exit 1
fi
# bash expands the glob into separate argv entries; a space-joined STRING relying on
# word-splitting breaks the moment a path contains a space, and this repo lives under "Magic AI".
shopt -s nullglob
CORPORA=(data/az/c_clone_*_b*/)
N=${#CORPORA[@]}
echo "$(date +%H:%M:%S) collection done: $N corpora"
if [ "$N" -lt 18 ]; then echo "expected 18 corpora, found $N -- STOPPING"; exit 1; fi

# ---- the SOLVER's value head ------------------------------------------------------------------
# What the combat solver ranks post-combat states with. forgevf_m10 is M10-only and was measurably
# out of domain on M13 (part of the -0.294 transfer collapse), so it is rebuilt on all six sets.
# ONE epoch: train_value overfit at 2 on the M10 rebuild -- labels are per GAME, so the sample count
# is games, not rows.
echo "$(date +%H:%M:%S) === value head ==="
$PY -m tools.train_value --corpus "${CORPORA[@]}" \
  --init checkpoints/p4pilot/gen052.pt \
  --out checkpoints/value/forgevf_m10m15.pt \
  --epochs 1 > logs/clone_build/value.log 2>&1
echo "  exit $?"
tail -4 logs/clone_build/value.log

# ---- the pilot CLONE (policy + value in ONE pass) ---------------------------------------------
# --value-w 1.0 (the default) trains the value head on every row in the same pass. The separate
# _vh refit is NOT redone: on the M10 rebuild a head on a frozen trunk scored 1.07 -> 0.707 against
# the full net's 0.634, i.e. slower for worse.
# *** --init IS OUR LATEST POLICY (p4pilot gen052), NOT THE OLD M10 CLONE (the user, 2026-09-17). ***
# We own no set-EVEN policy -- everything is M10-shaped -- so the choice is "M10-shaped but
# strongest" or neutral, and gen052 is the M10 clone plus 49 generations of R-NaD, at PARITY with
# Forge on M10 where the bare clone was -0.146.
# The objection I raised against it does NOT apply: gen052 carries the X-spell aversion (Fireball
# chosen 0 of 1,477 offers), but that is an absorbing state only under RL, where an action at p~0 is
# never sampled and so never earns a gradient. train_clone is SUPERVISED IMITATION -- every Forge
# decision is a labelled target regardless of our policy's probability on it, and Forge casts those
# spells -- so the aversion is trained out by construction rather than being inherited.
echo "$(date +%H:%M:%S) === clone (policy + value) ==="
$PY -m tools.train_clone --corpus "${CORPORA[@]}" \
  --init checkpoints/p4pilot/gen052.pt \
  --out checkpoints/clone/forge_clone_m10m15.pt \
  --epochs 1 > logs/clone_build/clone.log 2>&1
echo "  exit $?"
tail -6 logs/clone_build/clone.log

# ---- export both for the JVM ------------------------------------------------------------------
for pt in checkpoints/value/forgevf_m10m15 checkpoints/clone/forge_clone_m10m15; do
  [ -f "$pt.pt" ] || { echo "  MISSING $pt.pt -- not exporting"; continue; }
  # --model / --out (NOT --weights), and pass the card matrix + index explicitly so the exported
  # weights and the index agree on the matrix signature -- the Java loader refuses a mismatch.
  $PY -m tools.export_weights --model "$pt.pt" --out "$pt.bin" \
      --card-matrix data/az/card_matrix.bin --card-index data/card_index.txt \
      >> logs/clone_build/export.log 2>&1
  echo "  exported $pt.bin  exit $?  ($(ls -l $pt.bin 2>/dev/null | awk '{printf "%.1f MB", $5/1048576}'))"
done
echo "$(date +%H:%M:%S) STAGE 2-3 DONE -- next: phase4_loop --init, then launch (by hand)"
