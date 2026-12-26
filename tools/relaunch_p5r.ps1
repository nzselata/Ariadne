# Relaunch the p5r probe WITHOUT destroying the previous run's log.
#
# *** -RedirectStandardOutput TRUNCATES. *** A relaunch onto a fixed log name overwrites the previous
# run's raw log. Write each launch to its OWN timestamped file.
#
# *** THREE THINGS CHANGE AT THIS RELAUNCH, SO THE SERIES HAS A DISCONTINUITY HERE. ***
#   - the solver head is solverfit_p5vfit54k_head, a value-HEAD-only refit of forgevf_m10m15 on
#     duplicate-free self-play of the pilot (every p5r generation from here plays its combat with it);
#   - the pilot's label horizon (rnad_loop --roll-horizon default);
#   - the builder's mana net sees only the placed spells (-Daz.buildmanaspells, default on), with
#     data/az/p5r/builder_mana*.pt distilled into that view (originals kept as *.pre_spells.pt).
# A shift in the series from this generation cannot be attributed to any one of them alone.
#
# A LATER RELAUNCH adds SPELL deviations aimed at win-when-drawn gaps (phase4 --kinds default
# splash,spell; DraftRollout.DEV_WWD): the builder net now also learns from replayed swaps of its
# lowest-wwd played spell for its best on-colour benched one.
#
# A LATER RELAUNCH changes how the PILOT plays combat: outcomes the solver's overlay cannot model are
# rolled forward by Forge on a game copy (CombatRollout, -Daz.combatroll, default on), and the overlay
# itself gained the solver fixes (multi-block order, first/double strike, combat taxes, ...). Every
# generation from here plays and labels with that combat.
#
# A LATER RELAUNCH restarts gen 36 from scratch (the partial draft is kept as g036.pre_fix_partial) after three fixes
# that change what the draft and build nets are trained against:
#   - card_play_rates had stopped folding (a draft-step shard dir crashed it, and per-set play rates were keyed by the
#     set name alone), so win-when-drawn, the play rates, the conditional surface and the deviation statistics had
#     been frozen at an early generation. They now fold every generation; win-when-drawn was rebuilt to lean on the
#     current generations, the old estimate kept only as a per-card prior where fresh draws are too few.
#   - the per-card residual is recomputed from that table, so the card vector moves for the first time in many
#     generations;
#   - variable P/T amounts (Quag Sickness's -X/-X, Armored Ascension's +X/+X) now carry their sign in the card vector.
#
# A LATER RELAUNCH archives every evaluated generation whole (tools/archive_generation.py -> <work>/archive/gNNN/),
# so any eval generation can be restored exactly. It changes nothing the loop trains or plays.
#
# A LATER RELAUNCH (at the gen 46/47 boundary) changes how decks get their lands, so the series has a discontinuity:
#   - the mana step may not place a basic of a colour no placed card uses (-Daz.buildnodeadbasics, default on);
#   - the mana net, its export and its anchor were distilled to the sqrt(pips) teacher (on-colour duals first, basic
#     sources ~ sqrt(pips)), originals kept as *.pre_sqrt.*; and the mana anchor is now FROZEN
#     (phase4_loop --freeze-mana-anchor, default 1), so R-NaD pulls the mana net back toward that rule.
#   The partial gen 47 played with the old mana net was moved aside (g047.pre_manasqrt_partial).
#
# A LATER RELAUNCH (at the gen 47/48 boundary) adds the mana step's PIP ORDER (-Daz.buildmanapiporder, default on): a
# colour with more pips never ends with fewer sources. The trainer reads each mana row's legal set from its recorded
# candidates. It also starts the append-only deviation history (tools/deviation_history.py). The partial gen 48 built
# without the rule was moved aside (g048.pre_piporder_partial).
#
# A LATER RELAUNCH (at the gen 47/48 boundary) installs a NEW ENCODER LAYOUT and card vector, so the series has a
# discontinuity: race and turn-history scalars, 19 live per-card slots, the candidate EFFECT block, a deeper card-script
# parse (card vector 717 wide), and encoder/option fixes. Every net that reads the card vector was distilled to the net it
# replaces (originals kept as *.pre_nl.*); the pilot journal was cut back to gen 79. The combat solver is NOT replaced:
# it is the pre-change head read through its own frozen matrix (checkpoints/value/solverfit_teacher_prenl.bin and its
# .matrix sidecar), until a solver is trained on the new features. The value filter's feature ridge refits at gen 48.
# The pilot's optional-trigger rows are held to its own choices, no longer to the Forge clone (no --pilot-keep-ref).
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$out = "logs\p5r_probe_$stamp.log"
$err = "logs\p5r_probe_$stamp.err"
$p = Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList `
  "tools/phase4_loop.py","--work","data/az/p5r","--generations","100",`
  "--pilot-run","p5pilot","--pilot-init","checkpoints/p5pilot/gen031_draft_relaunch_init.pt",`
  "--solver-value","checkpoints/value/solverfit_teacher_prenl.bin","--no-solver-refit",`
  "--mull-head","data/az/mulligan_m10m15.mull.txt","--eval-every","3" `
  -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 30
"relaunched PID $($p.Id)  ->  $out"
Get-Process java -ErrorAction SilentlyContinue | Select-Object Id,@{n='MB';e={[int]($_.WorkingSet64/1MB)}}
