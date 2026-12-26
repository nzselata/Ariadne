# Ariadne

An agent that drafts, builds and plays Limited *Magic: The Gathering* under the full rules. Every game is played by
[Forge](https://github.com/Card-Forge/forge), an open-source rules engine; nothing here reimplements the rules.

Paper: *Human-Level Drafting, Deck Building and Play in Magic: The Gathering* (`paper/icml.tex`; arXiv link to follow).

## What it does

- **Plays** with a policy network trained by single-deviation self-play rollouts: each base game is replayed from the
  same seed with one decision changed, and the difference a few turns later is the label.
- **Fights** with a combat solver: attacks and blocks are a depth-two search over a learned value network, with the
  outcomes the search cannot predict resolved by Forge itself on exact game copies.
- **Never reads hidden information:** the opponent's hand enters only as its size, their library as an estimate, and a
  card drawn inside a lookahead copy as the mean of what it could have been.
- **Drafts and builds** with networks that start from imitation of human drafters and are trained on the outcomes of
  the games their decks play.
- **Is evaluated** against Forge's AI on paired, mirrored deals. Each deal is played twice with the seats swapped and
  scored +1 / 0 / −1.

## Versions

This is the code that the paper's gameplay results for the deployed pilot (pilot 607) were measured on, with the switches
that take one part of the agent away (`tools/arena.py --ablate`). The first commits hold an earlier version, measured with
pilot 46. The encoder layout must match a pilot's weights, and the loader checks it: a net trained on one layout is
refused by code built for another. The paper lists which pilot each result used; a few results came from other builds.

## Quick start

The code was developed and run on Windows (the build is a `.cmd` script).

1. Install Forge 2.0.14 and set `FORGE_HOME` to it.
2. Install JDK 25, point `SOURCE_JDK` and `RUNTIME` in `tools/jvm.py` at it, and run `python -m tools.jvm build`.
3. `pip install -r requirements.txt`, then build the card catalog: `python -m tools.build_catalog`.
4. Build the Java side and run the tests:

   ```
   cd forge-bridge && build.cmd
   python -m pytest
   ```

5. The trained weights and the evaluation decks are not in this repository and may be released later;
   without them the code builds and its tests run, but the paper's games cannot be replayed.

## Requirements

- **Forge 2.0.14:** the `forge-gui-desktop-…-jar-with-dependencies.jar` and its `res/` tree.
- **JDK 25:** every JVM runs a runtime image built by `tools/jvm.py`.
- **Python 3.11+** with the packages in `requirements.txt`, and a CUDA GPU for training. Evaluation also uses the GPU.
- **The card catalog,** `data/catalog.json` (every card's cost, type, rules text and P/T).
  - It is not included, because it is a copy of the cards' rules text.
  - `python -m tools.build_catalog` builds it from Scryfall's oracle-cards bulk data, downloaded on first use (about 200 MB).
  - The paper's catalog was built from Scryfall's 2026-07-25 snapshot. A newer snapshot differs where cards have since been printed or errata'd.

## Layout

| Path | What it is |
|---|---|
| `forge-bridge/src/` | The Java side: the actor that plays inside Forge, the state encoder, the combat solver, self-play and evaluation drivers |
| `forge-bridge/patch-src/` | Patched copies of Forge classes (per-thread RNG, game copies, hooks the bridge needs); compiled over Forge's own |
| `mtg_az/` | The policy/value network, the self-play server and the rollout trainer's support code |
| `mtg_deckbuild/` | Drafting and deckbuilding networks, card features, deck I/O |
| `mtg_embed/` | Card representation built from Forge's card scripts |
| `tools/` | Training loops, evaluation, exporters and analyses; each script's docstring states the question it answers |
| `tests/` | Fast tests (no JVM): encoder layout agreement between Java and Python, trainers, corpus reader, scoring |
| `webui/` | The page on which human testers drafted and played against the agent |
| `paper/` | The paper source, the record of every human test pod and scripts behind its tables |

## Evaluation

`tools/eval_vs_forge.py` plays a pilot against Forge's AI on a fixed set of deals and prints the pair score.
`tools/eval_paired_diff.py` compares two runs on the same deals, deal by deal, with a standard error. Full-stack
evaluations (draft, build and play, one agent seat among seven Forge drafters or the reverse) are
`tools/draft_eval_vs_forge.py`.

## Data

The 17lands public datasets are used under their terms and are not redistributed here; `tools/` contains the scripts
that fetch them. No card images are included.

## Licence

| What | Licence |
|---|---|
| Code | GPL-3.0 (`LICENSE`). The Java bridge links against Forge and `forge-bridge/patch-src/` modifies Forge's source, which is itself GPL-3.0 |
| Trained weights | CC BY-NC 4.0: free for noncommercial use, commercial use by agreement (`LICENSE-WEIGHTS.md`) |
| Evaluation deals and human test records | CC BY 4.0 (`LICENSE-DATA.md`) |

The text of the paper in `paper/` is not covered by these licences.
