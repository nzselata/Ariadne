# tools/ — find the tool before you write one

119 scripts. **Their names do not disambiguate them**, so searching `tools/` by filename keyword
finds the wrong one. This happened on 2026-08-04: the question was "play out Forge's game where it
won and compare it to what the agent did with that deck", a grep for `diverg|swept|analy` returned
two tools that both looked right and were both wrong, and the correct tool — `paired_deals.py`,
whose first line is *"Same deal, different pilot: what did Forge do that the agent did not?"* —
contains none of those words and could not be found that way.

**Search this file by QUESTION, not `tools/` by filename.** Every line below is the tool's own
docstring, so it is authoritative rather than a second description that can drift.

---

## "What did Forge do that the agent didn't?"

The round robin is mirrored: each deal is played twice with the pilots swapped, same shuffle. That
is the only comparison in the project that isolates decision-making from luck. Three tools, in the
order you want them:

| step | tool | what it gives you |
|---|---|---|
| 1. find the informative deals | `paired_deals.py` | the concordant pairs (agent lost BOTH / won BOTH); splits are the null and carry no signal |
| 2. read one deal move by move | `set_readout.py --on-play BG --on-draw BR` | turn-by-turn, both legs, agent and Forge side by side, with the identical-hands check printed |
| 3. whole-run summary | `rr_postmortem.py` | post-mortem for a mirrored-pair round robin (see `docs/eval_paired_design.md`) |

Related: `combat_profile.py` (combat behaviour, agent vs Forge side by side),
`wasted_turns.py` (did a player pass a whole turn with a play available),
`reconstruct_decision.py` (rebuild the exact board at one recorded decision).

**Do not reach for divergence-vs-`forge_eval`.** That analysis is dead: the `evaluate_candidates`
side-query that populated `forge_eval` was removed 2026-08-03 for perturbing play, so the field is
`None` in every corpus since. `analyze_divergences.py` was deleted for reporting a flattering
"0 divergences" on a 180-game set, and `analyze_swept_sets.py` for pairing on
`(net_label, opp_label)` — which swaps which slot a deck occupies and silently mixes two different
shuffles into one "pair". Reviving it wants post-hoc scoring into throwaway sessions; see the
`divergence-diagnosis-method` memory.

## "Is this engine change behaviour-neutral?"

For any `-Daz.*` performance flag or `patch-src/` edit. **Same winner is not the bar** — 79% of
deals are decided by the deal, so a change can flip decisions all game and land on the same result.

| tool | |
|---|---|
| `diff_corpus.py` | Are two self-play corpora bit-identical? The behaviour test for an engine optimisation. |
| `run_selfplay_java.ps1` | How do I launch the in-process Java self-play harness reproducibly by hand? Forwards to `python -m tools.jvm selfplay`, which owns the launch. |
| `compare_decision_streams.py` | Do two runs make the SAME DECISIONS, move for move — not just reach the same winners? |

`compare_decision_streams.py` is the three-arm form (A / B-as-control / C-with-the-flag). It
still works and is the fallback when a config cannot be made reproducible, but its control floor is
large enough to hide a small effect — it could only say `-Daz.nostash`'s 4.4% move divergence
"probably" was not real.

It compares three levels, and the middle one is what localises a fault:
**actual move** (never `move_id`, which is a position in the candidate list) / **candidate list**
(a difference here is a LEGALITY difference) / **state** (a difference here is the engine computing
something different from the same inputs). On 2026-09-04 `-Daz.pinstatics` showed 7 deals with
identical moves but different state; only the candidate lists said why — a stale pinned static had
changed a creature's attack/block legality, so it never attacked and stayed untapped. See
`docs/forge_perf_baseline.md`.

## "Can I trust this recorded data?"

| tool | |
|---|---|
| `check_seat_attribution.py` | Does each recorded decision credit the seat that actually made it? |
| `rr_repair_unpaired.py` | Find deals whose two halves ran at DIFFERENT seeds, and emit repair commands |
| `rr_merge_screened.py` | Score a screened round robin against the never-mulligan baseline |
| `train_serve_scalar_gap.py` | Which encoded inputs does the net meet at SERVE time that it never saw in TRAINING? |
| `train_serve_encode_diff.py` | Does what we WROTE DOWN encode to the same thing we SERVED? (needs a live bridge) |
| `block_policy_readout.py` | Does the net rank a FREE block above pass, and does it agree with the teacher? |

The recorded corpora are clean — the recorder bugs these tools were built during are all fixed and
the data re-collected. Use them to check the CURRENT pipeline, not to re-litigate old data.

`train_serve_scalar_gap.py` is the general detector for the costliest class here: an input whose
training and serving distributions do not overlap. Nothing else catches it — the shapes match, each
field is plausible in isolation, the corpus passes its seat-attribution gate, and every downstream
number stays believable. Two instances found on 2026-08-04, both reading 100%: `combat_block` and
`mulligan_bottom` had `active_player` hardcoded to the decider, which is impossible for a block and
meaningless before the game starts. The first presented as "the agent is bad at blocking" and was
nearly written off as a convergence problem. **Run it after any change to the recorders, the
encoder's scalar layout, or the serving path.**


`train_serve_encode_diff.py` is the paired counterpart: `train_serve_scalar_gap.py` compares two
CORPORA but encodes both through `replay_step_to_state`, so a defect in the replay path itself
appears on both sides and cancels. This one encodes the SAME position both ways -- live `/state`
as served, and the `board_summary` the recorder writes -- and diffs the tensors. There is no
threshold: they should be bit-identical. **Drive it with a piloted seat**, not two forge_ai
seats; a forge_ai seat never RAISES combat, so an all-AI run reports a clean bill of health
while testing none of the cases these bugs have actually lived in.

## "Run games / collect a corpus"

| tool | |
|---|---|
| `bridge_lib.ps1` | **THE one way to start a Forge bridge.** Dot-source it; do not reimplement it |
| `start_bridge.ps1` | Start ONE bridge and wait — so non-PowerShell callers share bridge_lib's rules |
| `run_parallel.ps1` | Generic: N bridges on consecutive ports + N sharded workers |
| `run_collect_m19.ps1` | Sharded forge_ai collection (defaults are MEASURED — read the header) |
| `collect_round_robin.py` | Round-robin self-play collection over a set of decks |
| `collect_forge_rr.py` | Round-robin evaluation of neural-MCTS vs the Forge AI |
| `run_forge_rr.ps1` | Parallel launcher for the 180-round fixed-seed round robin |
| `shard_io.py` | One definition of the sharded-output layout, and of reading it back |
| `work_claims.py` | Filesystem work claims: dynamic job allocation across sharded workers |
| `forge_paths.py` | Where Forge's resource tree is. ONE definition, derived from FORGE_HOME |
| `smoke_forge_bridge.py` | Smoke-test a bridge after a Forge upgrade |
| `autopilot_ab.py` | Does the all-Forge-AI autopilot path change who wins, or make games hang? |
| `straggler_readout.py` | Where does a step's wall go to stragglers? Per-phase utilisation, the idle TAIL, the slowest games (reads GameTimes' games.tsv) |

## "Is the search/net actually working?"

`search_vs_policy.py` (does search beat the raw policy head — the self-play precondition),
`policy_sharpness.py` (how peaked is a head, is its value calibrated — offline, no bridge),
`value_calibration.py` (is the value head calibrated, and where does it fail),
`bench_ismcts.py` (wall-clock cost of one search decision and where it goes),
`forced_win_probe.py` (does search find wins inside its horizon),
`root_fidelity_probe.py` (does the resumed root state match the live state),
`terminal_sign_probe.py`, `blocked_ismcts_probe.py`, `plan_reuse_ceiling.py`,
`reroot_ceiling_probe.py` (both: measure the ceiling BEFORE building the feature).

⚠ `search_live_stats.py` and `search_introspect_probe.py` call `evaluate_candidates`, which
perturbs play — their measurements are off-distribution.

## "Is the R-NaD update learning, and what is it pushing?"

Both run on ONE saved generation corpus plus the checkpoint that PLAYED it (the loop's
`gen<N-1>.pt` for corpus `c_<run>_g<N>`; keep corpora with `rnad_loop.py --keep-corpora`), and both
call `train_rnad`'s own `compute_targets` / `policy_loss`, so they measure the update that runs.

| tool | first line |
|---|---|
| `grad_snr.py` | Is one generation's gameplay policy gradient reward SIGNAL or noise, and how many games would make it signal? |
| `pass_cap_probe.py` | Is the net's decline-to-block (pass) probability CAPPED -- by the NeuRD gate, or by how the pass option is scored? |
| `train_rollout.py` | Train the policy on single-deviation ROLLOUTS (`rnad_loop --rollouts`): what did playing this alternative instead of the greedy pick do to the outcome? `--holdout-frac` answers whether that signal GENERALISES |
| `rollout_signal_by_phase.py` | Where in a game does rollout signal live? Graded \|A\| and winner-changed rate of rollout deviations, by game phase |
| `greedy_flips.py` | Which decisions did training actually CHANGE? Greedy-pick flip rate of each net vs a reference net, by decision type |

The loop journal carries the per-generation readouts: `gate_blocked` (overall and per decision
type), `actor_entropy_norm` / `actor_p_top` / `actor_by_type` (the actor's own policy on its corpus,
with p(pass) per type), `grad_norm_preclip`, and the serve JVM's `live_games*` leak counters.
`rnad_progress.py` and the arena ladder answer "is it still getting STRONGER" -- the ladder, not the
Forge series (memory: rnad-improved-to-gen38-then-stalled).

## "How strong is this gameplay net vs Forge, and where is the gap?"

| tool | first line |
|---|---|
| `eval_vs_forge.py` | How does one exported net score against Forge, paired and mirrored, on a chosen set of deals? `--graft-combat` / `--graft-spells` let Forge make that decision class for the NET's seat (the gap decomposition); `--graft-p` makes each grafted decision Forge's with probability p |
| `combat_relevance.py` | Which creatures in a deck pool carry combat-relevant abilities beyond P/T + keywords? (feeds the combat solver's equivalence rules, `docs/combat_solver_design.md`) |
| `launch_arm.ps1` | Launch one short EXPERIMENT ARM of the gameplay R-NaD loop, detached, branched from a base checkpoint (refuses while another arm runs) |
| `limited_decklist.py` | Which LIMITED decks should the gameplay agent play, and against whom? DraftPlay deck dumps -> .dck files + a within-pod decklist (`pair i j` lines) for any `--decks` |
| `eval_paired_diff.py` | Did agent B beat agent A on the SAME Forge deals, per deal? Paired difference of two evals, with its se and z |
| `winrate_by_length.py` | Are we losing the EARLY race and winning the grind? Win rate vs Forge by game length |

Same `--seed` and `--gen` (or the loop's `--eval-deals-gen`) means IDENTICAL deals, so two evals
compare per deal (common random numbers) rather than as two independent scores.

## "Is the COMBAT SOLVER's value head ranking well, and can it be trained to?"

The solver's quality IS its ranking function, and until 2026-09-16 nothing measured or trained that:
combat is declared by the solver rather than the policy, so it never entered the corpus and no rollout
deviated on it. `-Daz.rollcombat=N` replays the solver's RUNNER-UP at one declaration, which turns each
declaration into a same-seed pair. Read these in order; note H here is turns past the declaration and
**H=0 is the combat itself**, unlike `train_rollout --value-horizon 0`, which means the game outcome.

| tool | first line |
|---|---|
| `value_separation.py` | Does this value head SEPARATE nearby board states, or does it rate them all the same? |
| `combat_pair_readout.py` | Is the combat solver's RANKING right? Same-seed pairs where it played its runner-up instead |
| `combat_horizon_sweep.py` | At what HORIZON does a combat deviation's effect show up, and does the solver's margin predict it? |
| `train_solver_rank.py` | Train the combat solver's value head to RANK, from same-seed pairs where it played its runner-up |

A better FIT has been a worse RANKER here before (a refit took held-out MSE 0.565 -> 0.438 while the
top-2 margin halved and play got worse), so none of these numbers ship a head on their own: gate it on
a paired play eval.

## "Mulligan"

`train_mulligan_v2.py`, `eval_mulligan_v2.py` (held-out gates), `mulligan_probe.py` (net vs Forge
rate on matched hands), `mulligan_ev.py`, `mulligan_skill_decomposition.py`,
`extract_17lands_mulligan.py`, `mulligan_reconstruct.py`.

In OUR format: `extract_forge_mulligan.py` (`log_openers`: a corpus's kept opening hands and results, as a v2
corpus; `rnad_loop --log-openers`), `gate_mulligan_forge.py` (is a
v2 checkpoint fit to decide mulligans here -- calibration, price, rate, hump, deck-matched counterfactual),
`export_mulligan_v2.py` (the Java MulliganHead export, with parity fixtures). Memory:
mulligan-head-in-forge-format.

## "Drafting & deckbuilding"

**Self-play draft data (the corpus AWR can actually climb):**

| tool | the question it answers |
|---|---|
| `card_pick_drift.py` | Which CARDS does the drafter take higher than it used to, and higher than Forge? |
| `card_play_rates.py` | How often does a drafted card actually MAKE the deck, and how often has a deviation audited it? |
| `collect_selfplay_pods.py` | Which of OUR OWN draft picks won, when eight noisy copies of our drafter split the same packs? |
| `build_selfplay_draft_trajectories.py` | What win rate did our own drafted decks earn, and which picks earned it? |
| `p5_report.py` | How is the six-set draft loop doing, per set, 1v7 and 7v1 broken out? |
| `draft_p1p1_matrix.py` | Which card does the drafter take, pack 1 pick 1, against every other card? |

Use these, not `build_forgerr_draft_trajectories.py`, when the target is AWR. forgerr has all eight
seats running the identical Forge algorithm, so it holds no variation in DECISIONS for
advantage-weighted cloning to learn from -- drafters trained on it land at Forge parity on every
axis (see the memory `draft-build-stack-is-at-forge-parity`).

`draft_play_eval.py` (sharded draft-and-play: deck strength), `draft_heldout_eval.py`,
`draft_crossset_eval.py`, `m10_draft_eval.py`, `build_draft_dataset.py`,
`build_draft_trajectories.py`, `build_draft_outcomes.py`, `build_17lands_picks.py`,
`build_deckbuild_data.py`, `build_limited_deckbuild_dataset.py`, `build_sideboard_data.py`,
`run_play_eval.ps1`, `gen_multiset_oracle_data.ps1`.

## "What is a card worth?"

`ablate_card_values.py` (leave-one-out causal), `card_value_within_deck.py` (deck-controlled),
`card_value_readout.py` / `card_value_readout_matchup.py`, `opener_value.py`,
`fit_opener_value.py`, `collect_ever_drawn.py` / `run_ever_drawn.ps1`,
`collect_cube_opener_value.py`, `deck_value_advantage.py`, `deck_value_multilane.py`,
`deck_value_propagate.py`, `train_deck_value.py`, `diagnose_cube_scale.py`,
`check_land_dominance.py`, `run_ablation.ps1`, `run_cross_cube.ps1`.

## "Card strength & embeddings"

`regress_17lands_crossset.py` (all cards on ONE scale), `build_strength_targets.py`,
`sweep_strength.py`, `verify_anchored_strength.py`, `eval_contrast_pairs.py`,
`eval_encoder_lsv.py`, `embed_transfer_probe.py`, `estimate_rate_axis.py`,
`estimate_clause_values.py`, `estimate_rider_value.py`, `estimate_quantity_slopes.py`,
`ablate_text_vs_structured.py`, `rate_sensitivity_probe.py`, `train_rate_head_pickpass.py`,
`build_card_script_targets.py`, `gen_script_matrix.py`, `run_embed_viewer.ps1`.

`build_card_script_targets.py` extracts Forge's scripts as a TARGET for the text encoder;
`gen_script_matrix.py` writes them as the card REPRESENTATION itself, skipping the encoder.
`eval_encoder_lsv.py --scripts` is the arm that compares the two on held-out sets.

## "17lands data"

`fetch_17lands.py`, `fetch_17lands_cardstats.py`, `aggregate_17lands.py`, `add_skill_buckets.py`,
`fix_multiface_catalog.py`, `report_fdn_full.py`.

## Tests

`test_*.py` are runnable both as pytest (bridge-dependent ones SKIP with no bridge) and as
standalone CLIs. See `tests/README.md`. `find_string.py` greps a .jar's compiled classes for a
literal — useful when chasing behaviour into Forge itself.

---

## Adding a tool

Give it a docstring whose **first line states the question it answers**, not the method it uses —
that line is what lands in this index and it is the only thing that makes the tool findable. Then
add it to the right section above. If your new tool overlaps an existing one, say so in the
docstring: two tools that look like they answer the same question is the failure this file exists
to prevent.
