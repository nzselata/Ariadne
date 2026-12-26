#!/usr/bin/env bash
# Forge-vs-Forge games for the M10-M15 clone + value head, one batch per decklist chunk.
#
# *** ONE DECKLIST PER BATCH IS NOT A STYLE CHOICE. *** SelfPlay restarts the pairing list at 0 on
# every batch (game gi plays pairing gi % n), so N batches against one big decklist replay the same
# first matchups N times. The M10 rebuild hit this; the fix is 18 chunk decklists of 56 pods each,
# 3,136 within-pod ordered pairings apiece, one collect_forge_corpus batch per chunk.
#
# 18 x 3,136 = 56,448 games, the same volume the M10 rebuild used, now spread over six sets so the
# clone and the value head see every format they will be asked to play.
set -u
cd "/c/Users/Nadav/Documents/Magic AI" || exit 1
PY=.venv/Scripts/python.exe
W="C:/Users/Nadav/Documents/Magic AI/checkpoints/p4pilot/gen052.bin"   # ENCODER layout only; nothing is sampled
mkdir -p logs/clone_collect

for S in M10 M11 M12 M13 M14 M15; do
  for C in 0 1 2; do
    TAG="${S}_c${C}"
    OUT="data/az/c_clone_${TAG}"
    if [ -f "$OUT/format.json" ]; then echo "$(date +%H:%M:%S) $TAG already collected, skipping"; continue; fi
    echo "$(date +%H:%M:%S) === $TAG ==="
    $PY tools/collect_forge_corpus.py \
      --games 3136 --batch 3136 \
      --weights "$W" \
      --name "clone_${TAG}" \
      --decks "C:/Users/Nadav/Documents/Magic AI/data/az/limited/clone_${TAG}/decklist.txt" \
      --threads 12 --xmx 12g --seed 90001 \
      > "logs/clone_collect/${TAG}.log" 2>&1
    echo "  exit $? ; rows: $(ls -l ${OUT}/decision_type.npy 2>/dev/null | awk '{print $5}')"
  done
done
echo "$(date +%H:%M:%S) ALL DONE"
