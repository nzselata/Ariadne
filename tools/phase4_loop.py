"""Phase 4: ONE loop -- draft, build and play learn together from rollouts, every generation, on the same pods.

Draft -> build -> play is one policy.
A generation:
  1. DraftPlay, rollout mode (DraftRollout; -Daz.draftrollout, -Daz.slotlibrary): every pod drafted and built at
     --draft-temp (T=1, common random numbers; the land count greedy, 17 baked into its prior), every pairing played by
     OUR PILOT (greedy, solver + mulligan head); on the first --rollout-pods, per seat a pick / spell / mana deviation
     replayed on the same seeds with slot-held libraries. A pick deviation replays against the COUNTERFACTUAL FIELD
     (every seat re-drafted and rebuilt); a replay is played only if a changed card is in the top 7, or top 15
     without a mulligan. -> the sampled draft and build corpora, the deviations TSV (OUTCOME advantage), the decks.
  2. PLAY rollouts on those same decks: tools/rnad_loop.py, ONE generation per call (it resumes its own journal, so
     its anchor schedule and keep-KL to the clone carry on), on a within-pod decklist of this generation's decks.
  3. tools/train_draft_rollout.py: the drafter and the three builder nets on the deviations -- the pilot's update,
     same formula (mtg_az.rollout_loss) -- anchor refreshed every --anchor-every gens; no KL to the warm start.
  4. Export; every --eval-every gens, the FULL-STACK eval (tools/draft_eval_vs_forge.py with our pilot).
  2b. The OUTCOME gradient (m10f2's tools/train_draft_rnad.py, one R-NaD step) on EVERY pod's sampled drafts and
     spell/mana builds -- dense and on-policy -- BEFORE the rollout step, which then refines from where it leaves them.
Rollouts and the outcome gradient together: rollouts alone give the drafter too few rows per generation.

--frozen-draft BUNDLE trains the PILOT ALONE on decks drafted fresh every generation by a served agent bundle's drafter
and builders (frozen, its build settings, all seats ours, no games in the draft step): each generation drafts --pods
pods, plays one rnad_loop generation on their within-pod decklist (rollouts, or PPO with --pilot-ppo-clip), and every
--eval-every generations drafts --fresh-eval-pods more that nothing trains on and scores the newest pilot and --eval-ref
against Forge on the same deals of them (fresh_eval). An annealing run is a sequence of such runs, PPO and rollouts in
turn, each started from the previous phase's best generation.

--init builds the work dir from the 17lands-imitation WARM START (a fresh start -- draft nets trained under
Forge's pilot learned values for that pilot, not ours): drafter.pt copied; builder.pt split into land/spell; the land offset
folded into the land net (tools/fold_land_offset.py); the result frozen as anchor/ (the first anchor). A limited
deck's lands come from the limited mana solve (NetBuilder.limitedManaSolve), not from a net.

    .venv\\Scripts\\python.exe tools\\phase4_loop.py --work data\\az\\p4 --init --generations 40 \\
        --solver-value checkpoints\\value\\forgevf_m10.bin \\
        --mull-head data\\az\\mulligan_v2_m10.mull.txt
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = sys.executable
from tools import jvm   # noqa: E402  the launcher: runtime, classpath, Forge home, the junction
from tools.jvm import repo_path   # noqa: E402
from tools import pilot_registry   # noqa: E402  the served pilots a run starts from
from tools import card_value_filter as cvf   # noqa: E402  the published values (the swap pass's table)
from tools import agent_bundle as ab   # noqa: E402  the stack: one directory of nets and tables (-Daz.stack)
FORGE = jvm.forge_home()
ROLES = ("land", "spell")


def run(cmd, log: Path | None = None, cwd=ROOT, check=True):
    cmd = [str(c) for c in cmd]
    if log is None:
        p = subprocess.run(cmd, cwd=str(cwd))
    else:
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            p = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT)
    if check and p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd[:4])} ... see {log}")
    return p.returncode


def refresh_residual(a, set_list, g: int) -> dict:
    """Recompute the per-card residual from THIS generation's win-when-drawn and rebuild the card
    representation around it.

    *** THE RESIDUAL IS THE ONLY PLACE PER-CARD VALUE CAN LIVE, SO IT MUST NOT GO STALE. ***
    The script features generalise; they cannot price a card whose value sits in a label almost
    nothing else carries -- many active labels fire on two cards or fewer, and
    `S:Continuous:control` (the whole of Mind Control) fires on ONE. A ridge on the full vector
    explains only part of wwd. The residual carries the rest, and wwd moves every generation, so a
    frozen residual is a frozen opinion: Unholy Strength stays bad because it was bad twenty
    generations ago, not because it still is.

    *** ORDER MATTERS: THIS RUNS AFTER export(), WITH NO CORPUS PENDING. *** A corpus records the
    matrix signature it was collected under and RnadCorpus refuses a mismatch, so changing the
    matrix between collection and training would reject the generation's own data. Here the
    corpora are already consumed and the next draft step reads a consistent set of artifacts.

    *** EVERY .bin THAT STAMPS THE SIGNATURE IS RE-EXPORTED. *** Only the residual VALUES change,
    so no checkpoint needs remapping -- the widths are identical and the trained weights stay
    valid. But the signature is a digest of the matrix, so it moves anyway, and a weights file
    addressing the old one is refused by Java at load ("Card rows would resolve to different
    cards"). That refusal already cost one relaunch when the SOLVER VALUE net was forgotten.
    """
    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
    t = time.time()
    res = a.work / "card_residual.tsv"
    rc = run([PY, "-m", "tools.build_card_residual", "--wwd", a.work / "wwd.tsv",
              "--support", a.work / "wwd_support.tsv", "--matrix", ACTIVE_EMBED_MATRIX,
              "--out", res], log=a.work / "residual.log", check=False)
    if rc != 0 or not res.exists():
        print(f"gen {g}: residual refresh SKIPPED (build failed, rc={rc}); "
              f"the card matrix keeps its previous column", flush=True)
        return {"failed": rc}
    return rebuild_representation(a, set_list, g, res, t)


def rebuild_representation(a, set_list, g: int, res: Path, t: float) -> dict:
    """Rebuild the card index, card matrix and draft universe around a residual file, and re-export every
    weights file that stamps the matrix signature."""
    from mtg_az.embeddings import ACTIVE_EMBED_MATRIX
    # the GIH columns (tools/card_value_filter gih-init), before the residual, once the run has them
    gih = ["--gih", a.work / "card_gih.tsv"] if (a.work / "card_gih.tsv").exists() else []
    # and each card's ATA / ALSA in our pods (tools/card_play_rates), after GIH, once the run has them
    if (a.work / "card_draft_position.tsv").exists():
        gih += ["--position", a.work / "card_draft_position.tsv"]
    run([PY, "-m", "tools.gen_card_index", "--embed-matrix", ACTIVE_EMBED_MATRIX,
         "--residual", res, *gih, "--out", index_path(a)], log=a.work / "residual.log")
    run([PY, "-m", "tools.export_card_matrix", "--embed-matrix", ACTIVE_EMBED_MATRIX,
         "--residual", res, *gih, "--card-index", index_path(a), "--out", matrix_path(a)], log=a.work / "residual.log")
    run([PY, "-m", "tools.export_draft_universe",
         *(["--cube", cube_deck(a), "--code", set_list[0]] if a.cube else ["--sets", ",".join(set_list)]),
         "--residual", res, *gih, "--matrix", matrix_path(a), "--card-index", index_path(a), "--out", universe_path(a)],
        log=a.work / "residual.log")
    # The sig-carrying exports, from the checkpoints they were made from.
    redone = []
    for b in ([] if a.frozen_pilot else [pilot_bin_for(a, g + 1)]) + [solver_value_for(a)]:
        pt = Path(str(b)[:-4] + ".pt")
        if pt.exists():
            run([PY, "-m", "tools.export_weights", "--model", pt, "--out", b, "--card-index", pilot_index_for(a)],
                log=a.work / "residual.log")
            redone.append(b.name)
    vals = [float(ln.split("\t")[1]) for ln in res.read_text(encoding="utf-8").splitlines()[1:]
            if len(ln.split("\t")) > 1]
    nz = [v for v in vals if v != 0.0]
    out = {"cards": len(vals), "measured": len(nz), "seconds": round(time.time() - t, 1),
           "sd": round(statistics.pstdev(nz), 5) if len(nz) > 1 else 0.0, "reexported": redone}
    print(f"gen {g}: residual refreshed -- {out['measured']} of {out['cards']} cards measured, "
          f"sd {out['sd']}, re-exported {', '.join(redone) or 'nothing'} ({out['seconds']:.0f} s)",
          flush=True)
    return out


def export(work: Path, a=None):
    run([PY, "-m", "tools.export_draft_weights", "--model", work / "drafter.pt", "--out", work / "drafter_cur.bin"])
    for r in ROLES:
        run([PY, "-m", "tools.export_builder_weights", "--model", work / f"builder_{r}.pt",
             "--out", work / f"builder_{r}_cur.bin"])
    # The spell net's sideboard head reads each card's within-set win-when-drawn z from a sidecar beside the blob
    # (NetBuilder.loadSbWwd refuses to board without it); rewritten every export so it follows the value filter.
    if (work / "value_filter.json").exists():
        run([PY, "-m", "tools.export_sideboard_wwd", "--blob", work / "builder_spell_cur.bin",
             "--value-filter", work / "value_filter.json",
             *(["--universe", universe_path(a), "--matrix", matrix_path(a)] if a is not None else [])])


def snapshot_nets(work: Path, g: int, a=None) -> None:
    """Archive this generation's drafter and builders under nets/g<NNN>/.

    *** THE PILOT KEEPS EVERY GENERATION AND THE DRAFTER KEPT NONE. *** rnad_loop writes
    checkpoints/<run>/gen<NNN>.pt per generation, so the pilot's whole trajectory is
    reconstructible; the drafter and the three builder nets were overwritten in place every
    generation, leaving only the live net and `anchor/`
    (refreshed every --anchor-every). So "when did this card's valuation move, and did it move
    smoothly?" was unanswerable for the half of the system where card valuation LIVES -- the
    gen-14 comparison in this session only existed because a probe output happened to be saved.

    Cheap relative to what it buys: tens of MB a generation, against a generation that already
    writes corpora many times that and deletes them.
    """
    dst = work / "nets" / f"g{g:03d}"
    if dst.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    # *** ARCHIVE THE CARD REPRESENTATION WITH THE NETS, NOT JUST ITS DIGEST. ***
    # The residual refresh rewrites data/az/card_matrix.bin EVERY generation, so a net restored
    # from here met a different card representation than the live one -- meta.json records the
    # digest so the mismatch is detectable, but detecting it does not let you undo it. The three
    # residual state files go too: without them a restored generation cannot reproduce its own
    # shrinkage (rampcount and seramp are counters, not derivable from anything else).
    extra = [matrix_path(a), universe_path(a),
             work / "card_residual.tsv", work / "card_residual.rampcount",
             work / "card_residual.seramp", work / "card_residual.support_hw.tsv",
             # the value filter's whole state and the pinned column scale: each card's estimate is a function
             # of every generation folded so far, not recomputable from one generation's files
             work / "value_filter.json", work / "card_residual.tsv.scale", work / "wwd.tsv"]
    for name in ("drafter.pt", *(f"builder_{r}.pt" for r in ROLES)):
        src = work / name
        if src.exists():
            try:
                shutil.copyfile(src, dst / name)
            except OSError as e:                 # an archive must never stop the loop
                print(f"gen {g}: snapshot of {name} failed ({e})", flush=True)
                return
    for src in extra:
        if src.exists():
            try:
                shutil.copyfile(src, dst / src.name)
            except OSError as e:
                print(f"gen {g}: snapshot of {src.name} failed ({e})", flush=True)
    # *** SAY WHAT THESE NETS ARE, BECAUSE THE DIRECTORY NUMBER IS AMBIGUOUS AND THE MATRIX IS NOT
    # RECOVERABLE LATER. *** `g019` holds the nets exported at the END of generation 19, which are
    # the ones that PLAY generation 20 -- so "the gen-19 drafter" is easily misreported for a net
    # trained through gen 18. Worse, refresh_residual rewrites
    # data/az/card_matrix.bin every generation, so a snapshot's card representation is GONE once the
    # next refresh runs: without the signature here there is no way to tell, later, which matrix a
    # given checkpoint's weights were fitted against. (The draft corpora record az.pilotmatrix as a
    # PATH -- a path cannot detect that the file's contents changed, so nothing refuses a stale
    # retrain.)
    # *** RECORD THE DIGEST, NOT JUST THE SIG -- THE SIG DOES NOT COVER THE RESIDUAL COLUMN. ***
    # matrix_sig is sha256 over the SHAPE plus the first 64 rows, and rows 0..63 carry no residual.
    # So rescaling that column left the sig IDENTICAL while the representation changed underneath
    # every archived net: an archived net and the new matrix reported matching sigs on incompatible
    # scales, and restoring it gave a net whose residual input was far off what its weight was fitted
    # for, while every guard said fine.
    # `digest` IS computed over every byte (tools/export_card_matrix.matrix_digest), so it moves when
    # the content does. Same failure class as the draft corpora recording az.pilotmatrix as a PATH:
    # an identity check that does not cover the thing that actually changes.
    meta = {"trained_through_gen": g, "plays_gen": g + 1,
            "card_matrix_sig": None, "card_matrix_digest": None, "card_matrix_mtime": None}
    mx = matrix_path(a)
    try:
        raw = mx.read_bytes()[:256]
        if raw[:4] == b"AZM1":
            n = int.from_bytes(raw[4:8], "little")
            meta["card_matrix_sig"] = raw[8:8 + n].decode()
            o = 8 + n
            d = int.from_bytes(raw[o:o + 4], "little")
            meta["card_matrix_digest"] = raw[o + 4:o + 4 + d].decode()
        meta["card_matrix_mtime"] = round(mx.stat().st_mtime)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        print(f"gen {g}: snapshot meta could not read the matrix sig ({e})", flush=True)
    (dst / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"gen {g}: archived drafter + builders -> {dst} "
          f"(plays gen {g + 1}, matrix {meta['card_matrix_sig']})", flush=True)


BLOCK_OF = {"M10": "Magic 2010", "M11": "Magic 2011", "M12": "Magic 2012",
            "M13": "Magic 2013", "M14": "Magic 2014", "M15": "Magic 2015", "FDN": "Foundations"}


def _uni(a) -> Path | None:
    return getattr(a, "universe_dir", None) if a is not None else None


def matrix_path(a) -> Path:
    """The card matrix this run's drafter, builders and pilot read and its residual refresh rewrites: the run's own under
    --universe-dir, else the shared limited one."""
    return _uni(a) / "card_matrix.bin" if _uni(a) else ROOT / "data" / "az" / "card_matrix.bin"


def run_names(a) -> dict:
    """set -> the universe's card names, from THIS run's universe and matrix. A deviation's slot index names a card only
    in the universe it was drafted from: the shared files are another build's under --universe-dir."""
    from tools.draft_state import load_universe
    return {st: list(u.names) for st, u in load_universe(universe_path(a), matrix_path(a)).items()}


def universe_path(a) -> Path:
    return _uni(a) / "draft_universe.bin" if _uni(a) else ROOT / "data" / "az" / "draft_universe.bin"


def index_path(a) -> Path:
    if getattr(a, "frozen_draft", None):
        return a.frozen_draft / "card_index.txt"
    return _uni(a) / "card_index.txt" if _uni(a) else ROOT / "data" / "card_index.txt"


def opp_prior_path(a) -> Path:
    return _uni(a) / "opp_prior.tsv" if _uni(a) else ROOT / "data" / "az" / "opp_prior.tsv"


def decklist_name(a, g: int) -> str:
    """The generation's within-pod decklist under data/az/limited/: a run with its own universe names it after its work
    dir, so it never overwrites another run's p4_gNNN (pilot configs point at those)."""
    return f"{a.work.name}_g{g:03d}" if _uni(a) or getattr(a, "frozen_draft", None) else f"p4_g{g:03d}"


def cube_deck(a) -> Path:
    return FORGE / "res" / "cube" / f"{a.cube}.dck"


# DraftPlay drafts a Forge cube when its block name carries this prefix (DraftPlay.CUBE_PREFIX).
CUBE_PREFIX = "cube:"

# The shared limited representation and opponent prior. A run with its own universe must never write them: constructed
# self-play reads this matrix by default, and its residual column is the limited loop's.
SHARED_FILES = (ROOT / "data/az/card_matrix.bin", ROOT / "data/az/draft_universe.bin", ROOT / "data/card_index.txt",
                ROOT / "data/az/opp_prior.tsv")


def shared_digests() -> dict:
    import hashlib
    out = {}
    for f in SHARED_FILES:
        out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    return out


def check_shared(a, where: str) -> None:
    """With --universe-dir: the shared files are what they were when this run first launched, or the run stops. A
    path this loop failed to thread through to a child would otherwise write over another run's inputs silently."""
    if not _uni(a):
        return
    rec = a.work / "shared_digests.json"
    now = shared_digests()
    if not rec.exists():
        rec.write_text(json.dumps(now, indent=1), encoding="utf-8")
        return
    # keyed by the path inside the repo: a record written under the repo's other spelling ("Magic AI", the junction)
    # names the same files, and a spelling is not a change
    def inside(k: str) -> str:
        k = k.replace("\\", "/")
        return k[k.find("/data/") + 1:] if "/data/" in k else k
    was = {inside(k): v for k, v in json.loads(rec.read_text(encoding="utf-8")).items()}
    moved = [f for f in now if now[f] != was.get(inside(f))]
    if moved:
        raise SystemExit(f"{where}: shared file(s) changed since this run's first launch: {moved}. Something wrote "
                         f"the shared representation; find it before going on (delete {rec} only if another run "
                         f"changed them on purpose).")


def init_from_nets(a) -> None:
    """--init-nets: the work dir's drafter and builders from a prepared dir (tools/builder_land_head.py), frozen as
    anchor/ (the first anchor), exported -- init_work's tail, from these nets."""
    w = a.work
    if (w / "drafter.pt").exists() and not a.force_init:
        raise SystemExit(f"{w} already has a drafter.pt; --force-init to rebuild it from {a.init_nets}")
    w.mkdir(parents=True, exist_ok=True)
    for name in ("drafter.pt", *(f"builder_{r}.pt" for r in ROLES)):
        shutil.copyfile(a.init_nets / name, w / name)
    snapshot(w, w / "anchor")
    export(w, a)
    print(f"initialised {w} from {a.init_nets}", flush=True)


def snapshot(work: Path, dest: Path, roles=ROLES):
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "drafter.pt", dest / "drafter.pt")
    for r in roles:
        shutil.copyfile(work / f"builder_{r}.pt", dest / f"builder_{r}.pt")


def init_work(a):
    """The warm start, reset (see the module docstring)."""
    from tools import factored_build as FB
    w = a.work
    if (w / "drafter.pt").exists() and not a.force_init:
        raise SystemExit(f"{w} already has a drafter.pt; --force-init to rebuild it from the warm start")
    w.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.warm / "drafter.pt", w / "drafter.pt")
    FB.split_warm_start(a.warm / "builder.pt", w)
    pools = [str(p) for p in a.pools_corpus]
    run([PY, "tools/fold_land_offset.py", "--work", w, "--no-anchors", "--corpus", *pools], log=w / "init_fold.log")
    snapshot(w, w / "anchor")
    export(w)
    print(f"initialised {w} from the warm start {a.warm}", flush=True)


def journal_gens(j: Path) -> int:
    if not j.exists():
        return 0
    n = 0
    for line in j.read_text(encoding="utf-8").splitlines():
        try:
            if "gen" in json.loads(line).get("p4", {}):
                n += 1
        except ValueError:
            pass
    return n


def set_aside(path: Path, work: Path, name: str) -> Path:
    """Move {@code path} into <work>/_stopped/<name> -- never deleted: purging a step's data is the user's decision.

    A restart used to delete a killed step's partial corpora and unfinished set directories outright; they are kept
    here instead, under a name no later move overwrites (a counter is appended when it exists).
    """
    root = work / "_stopped"
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    k = 1
    while dest.exists():
        dest = root / f"{name}.{k}"
        k += 1
    shutil.move(str(path), str(dest))
    return dest


def park_finished_chunks(gdir: Path, work: Path) -> list[tuple[Path, Path]]:
    """Move every FINISHED draft chunk of a generation (a shard dir with chunk_done.json and its deviations.tsv, at
    <gen>/s* or <gen>/<SET>/s*) out of the generation, whole, before the wipe; restore_parked puts them back, and the
    draft step then reuses them ("already done").

    *** A FINISHED CHUNK IS NOT A STOPPED ONE. *** It deletes its resume.tsv when it finishes, so a restart before the
    generation was marked done set it aside with the rest -- and its draw log, carried only beside a resume.tsv, was
    lost: its base games came back from resume.bin while its card draws did not (vc15 g005 kept 3,582 of 26,851 rows).
    """
    parked = []
    if not gdir.exists():
        return parked
    root = work / ("_parked_" + gdir.name)
    for sdir in sorted(list(gdir.glob("s*")) + list(gdir.glob("*/s*"))):
        if sdir.is_dir() and (sdir / "chunk_done.json").exists() and (sdir / "deviations.tsv").exists():
            rel = sdir.relative_to(gdir)
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(sdir), str(dest))
            parked.append((dest, rel))
    return parked


def restore_parked(gdir: Path, parked: list[tuple[Path, Path]]) -> None:
    for src, rel in parked:
        (gdir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(gdir / rel))
    if parked:
        shutil.rmtree(parked[0][0].parents[len(parked[0][1].parts) - 1], ignore_errors=True)


def resume_blobs(gdir: Path) -> dict[Path, bytes]:
    """The resume logs of a generation's unfinished chunks, and the draw logs beside ANY of them (resume.bin or .tsv):
    the games a resume log holds are not replayed, so their per-card draws exist only in these rows."""
    if not gdir.exists():
        return {}
    shards = list(gdir.glob("s*")) + list(gdir.glob("*/s*"))
    out = {}
    for sdir in shards:
        logs = list(sdir.glob("deviations.tsv.resume.*"))
        if not logs:
            continue
        for p in logs + list(sdir.glob("draw_log.tsv*")):
            out[p.relative_to(gdir)] = p.read_bytes()
    return out


def value_ramp(a, g: int, w: float) -> float:
    """A card-value weight at generation g: 0 at the start, full at --value-ramp-gens (keyed on the absolute generation,
    so a resumed run picks up where the accumulated win-when-drawn is)."""
    if a.value_ramp_gens <= 0:
        return w
    return round(w * min(1.0, (g + 1) / float(a.value_ramp_gens)), 4)


def outcome_train_cmd(a, g: int, gdir: Path, mix_d: list, mix_b: list, play_est_args: list, pool_args: list) -> list:
    """The outcome step's train_draft_rnad command for generation g: the one the loop runs, and the one an offline
    check of a training change must run, so the two cannot drift apart."""
    def ramp(w: float) -> float:
        return value_ramp(a, g, w)
    return [PY, "-m", "tools.train_draft_rnad", "--draft-corpus", *mix_d, "--build-corpus", *mix_b,
         *play_est_args, *pool_args, "--universe", universe_path(a), "--matrix", matrix_path(a),
         "--drafter", a.work / "drafter.pt", "--drafter-anchor", a.work / "anchor" / "drafter.pt",
         "--builder-work", a.work, "--build-lr", str(a.og_build_lr), "--build-roles", a.og_build_roles,
         "--out-drafter", a.work / "drafter.pt", "--eta", str(a.og_eta), "--lr", str(a.og_lr),
         "--rank-weight", str(a.og_rank_weight), "--rank-margin", str(a.og_rank_margin),
         "--rank-min-neff", str(a.og_rank_min_neff),
         "--draft-credit", getattr(a, "draft_credit", "pick"),
         "--card-term-share", str(getattr(a, "card_term_share", 0.25)),
         "--build-ppo-clip", getattr(a, "build_ppo_clip", "deck"),
         "--build-minibatch", str(getattr(a, "build_minibatch", 0)),
         "--ppo-eps", str(getattr(a, "ppo_eps", 0.2)), "--ppo-dual-clip", str(getattr(a, "ppo_dual_clip", 3.0)),
         *(["--build-ppo-eps", str(a.build_ppo_eps)] if getattr(a, "build_ppo_eps", None) is not None else []),
         *(["--build-critic", str(a.build_critic), "--build-critic-lambda", str(a.build_critic_lambda),
            "--build-critic-credit", a.build_critic_credit,
            "--build-critic-centre" if a.build_critic_centre else "--no-build-critic-centre"]
           if getattr(a, "build_critic", None) else []),
         "--value-head-weight", str(getattr(a, "value_head_weight", 0.0)),
         "--build-credit", getattr(a, "build_credit", "pair"),
         *([] if getattr(a, "train_drafter", True) else ["--no-train-drafter"]),
         # *** THE DRAFTER'S STEP COUNT. ***
         # full_batch defaults True in train_draft_rnad, so epochs == optimizer steps. ONE Adam
         # step per generation, against the pilot's thousand-odd, barely moves the ordering over
         # many generations and makes every loss-term change read as "no detectable effect" --
         # a correct gradient applied once an hour.
         "--epochs", str(a.og_epochs),
         "--batch", "256", "--alpha", "1.0", "--gate", "floor", "--gate-floor", "1e-3",
         "--play-rates", a.work / "play_rates.tsv", "--play-weight", str(a.play_weight),
         "--dwwd-lift-pow", str(a.dwwd_lift_pow), "--play-lift-pow", str(a.play_lift_pow),
         "--build-discount", a.build_discount, "--draft-discount", a.draft_discount,
         # *** RAMP THE CARD-VALUE WEIGHTS IN. ***
         # Win-when-drawn's per-card estimate is NOISE early: in generation 1 a card gets few
         # sightings, and the SE is larger than the whole across-card signal spread. Only the
         # decay's multi-generation window brings SE well under it. Starting both
         # terms at full strength would spend the first ten generations training the nets
         # toward sampling noise, and (unlike a bad hyperparameter) that damage persists in
         # the weights. Linear ramp over --value-ramp-gens, then full strength.
         # The BUILDER plays more of what wins when drawn -- the only per-card signal with
         # enough data to rank cards. A nudge, not an override: watch colours_mean.
         *(["--wwd", a.work / "wwd.tsv", "--wwd-weight", str(ramp(a.wwd_weight))]
           if (a.work / "wwd.tsv").exists() and ramp(a.wwd_weight) > 0 else []),
         # And the DRAFTER's own line to card value, CONDITIONAL on the seat's own draft:
         # on-colour playability x wwd, discounted by colour fit at the pick and how late it
         # is. The marginal play rate cannot do this -- it is far higher on-colour than off,
         # a gap flat across card quality, so it discounts an off-colour BOMB by a number
         # that is really about colour frequency.
         *(["--dwwd-weight", str(ramp(a.dwwd_weight))]
           if all((a.work / f).exists() for f in
                  ("wwd.tsv", "play_oncolour.tsv", "play_lift.tsv")) and ramp(a.dwwd_weight) > 0
           else []),
         # *** THE CONDITIONAL PLAY TABLES GO WITH THE PLAY TERM, NOT WITH THE CARD-VALUE TERM. *** The play cost
         # reads them to ask "will this card make THIS seat's deck"; without them it falls back to the marginal play
         # rate, which rewards off-colour picks. Passed only with dwwd, a run that turned the card-value term off lost
         # the conditional play term with it.
         *(["--play-oncolour", a.work / "play_oncolour.tsv", "--play-lift", a.work / "play_lift.tsv"]
           if all((a.work / f).exists() for f in ("play_oncolour.tsv", "play_lift.tsv"))
           and (a.play_weight > 0 or ramp(a.dwwd_weight) > 0) else []),
         "--seed", str(a.seed + g), "--journal", gdir / "outcome.jsonl"]


def rollout_train_cmd(a, g: int, sdir: Path, journal: Path) -> list:
    """The rollout step's train_draft_rollout command for ONE set's chunk dir of generation g (its deviations.tsv and
    d/ b/ corpora), training the nets in a.work in place: the one the loop runs, and the one an offline check of a
    training change must run, so the two cannot drift apart."""
    return [PY, "tools/train_draft_rollout.py", "--deviations", sdir / "deviations.tsv",
            "--draft-corpus", sdir / "d", "--build-corpus", sdir / "b",
            "--drafter", a.work / "drafter.pt", "--builder-work", a.work,
            "--out-drafter", a.work / "drafter.pt", "--out-builder-work", a.work,
            "--drafter-anchor", a.work / "anchor" / "drafter.pt", "--builder-anchor-work", a.work / "anchor",
            "--epochs", str(a.draft_epochs), "--lr", str(a.draft_lr),
            "--build-credit", getattr(a, "build_credit", "pair"),
            *([] if getattr(a, "train_drafter", True) else ["--no-train-drafter"]),
            *([] if getattr(a, "roll_deck_lr", None) is None else ["--deck-lr", str(a.roll_deck_lr)]),
            "--universe", universe_path(a), "--matrix", matrix_path(a),
            "--journal", journal]


def resolve_args(a):
    """The parsed arguments resolved and checked as main does it before the run starts: absolute work and universe
    dirs, the cube's block, the frozen pilot's checks and run name. An offline tool that rebuilds `a` from the run's
    launch line calls this, so it reads the loop's own paths."""
    a.work = a.work.resolve()
    if a.universe_dir is not None:
        a.universe_dir = a.universe_dir.resolve()
        for f in ("card_matrix.bin", "card_index.txt", "draft_universe.bin"):
            if not (a.universe_dir / f).exists():
                raise SystemExit(f"--universe-dir {a.universe_dir} has no {f}")
    if a.cube:
        if a.universe_dir is None:
            raise SystemExit("--cube needs --universe-dir: a cube's universe is never the shared limited one")
        if len([x for x in a.sets.split(",") if x.strip()]) != 1:
            raise SystemExit("--cube drafts ONE universe: give its code alone in --sets")
        if not cube_deck(a).exists():
            raise SystemExit(f"--cube: no {cube_deck(a)}")
        a.block = CUBE_PREFIX + a.cube
    if a.frozen_pilot:
        if not a.frozen_pilot.exists() or a.frozen_pilot.suffix != ".bin":
            raise SystemExit(f"--frozen-pilot {a.frozen_pilot}: not an exported pilot .bin")
        if a.frozen_pilot_matrix is None or not a.frozen_pilot_matrix.exists():
            raise SystemExit("--frozen-pilot needs --frozen-pilot-matrix, the matrix that pilot was trained on")
        if " " in str(a.frozen_pilot_matrix.resolve()) and " " in str(a.frozen_pilot_matrix):
            raise SystemExit("--frozen-pilot-matrix must be a path without spaces (use the space-free junction)")
        if a.solver_refit:
            raise SystemExit("--solver-refit trains on the pilot's own games; it has no place beside --frozen-pilot")
        a.pilot_run = a.pilot_run or a.frozen_pilot.resolve().parent.name     # names the archive bundle's pilot
        a.mull_refresh_every = 0
    elif a.pilot_run is None:
        raise SystemExit("--pilot-run is required unless --frozen-pilot is given")
    if getattr(a, "frozen_draft", None) is None:
        if a.build_bundle is None:
            raise SystemExit("--build-bundle is required: the served bundle whose build settings the run builds with")
        a.build_bundle = a.build_bundle.resolve()
        if not (a.build_bundle / "azagent.properties").is_file():
            raise SystemExit(f"--build-bundle {a.build_bundle}: no azagent.properties, not an agent bundle")
        roles = ab.bundle_stack_sources(a.build_bundle)
        for role in ("mana_worth", "goldfish_facts"):
            if role not in roles:
                raise SystemExit(f"--build-bundle {a.build_bundle}: no {ab.STACK_NAMES[role]}, so it cannot build a "
                                 "limited deck")
        fl = bundle_prop(a.build_bundle, "az.buildfixedlands")
        if fl is not None and int(fl) != a.fixed_lands:
            raise SystemExit(f"--fixed-lands {a.fixed_lands} but the build bundle plays {fl}: the run would build unlike "
                             "the served bots")
    elif a.build_bundle is not None:
        raise SystemExit("--frozen-draft builds with its own bundle's settings: no --build-bundle")
    if getattr(a, "frozen_draft", None) is not None:
        a.frozen_draft = a.frozen_draft.resolve()
        need = ("azagent.properties", "drafter.bin", "builder_spell.bin", "builder_land.bin",
                "draft_matrix.bin", "draft_universe.bin", "card_index.txt", "card_matrix.bin", "opp_prior.tsv")
        missing = [f for f in need if not (a.frozen_draft / f).exists()]
        if missing:
            raise SystemExit(f"--frozen-draft {a.frozen_draft}: not an agent bundle with a draft stack (no {missing})")
        if a.frozen_pilot or a.universe_dir is not None:
            raise SystemExit("--frozen-draft trains the pilot alone on the bundle's draft stack: no --frozen-pilot, "
                             "no --universe-dir")
        if a.pilot_ppo_clip > 0 and a.pilot_ppo_critic_init is None:
            raise SystemExit("--pilot-ppo-clip needs --pilot-ppo-critic-init")
        if a.fresh_eval_pods and a.eval_ref is None:
            raise SystemExit("--fresh-eval-pods needs --eval-ref, the pilot every generation is paired against")
        a.mull_refresh_every = 0
    return a


def eval_cmd(a, g: int, st: str, dump_dir: Path, extra_jvm: str = "") -> list:
    """The full-stack eval's command for set `st` after generation g (tools/draft_eval_vs_forge.py, T0, both directions):
    the one the loop runs, and the one an offline arm of the eval must run, so the two cannot drift apart. `extra_jvm`
    goes after every flag the loop sets (an arm's build option, e.g. -Daz.buildtwocolour=true)."""
    return [PY, "tools/draft_eval_vs_forge.py", "--set", st, "--block", BLOCK_OF.get(st, a.block),
            "--pods", str(a.eval_pods), "--work", a.work, "--temps", "0",
            # every seat's deck and who won each game, so a result can be split by the decks we built
            "--dump-dir", dump_dir,
            "--pilot-weights", pilot_bin_for(a, g + 1),
            # a frozen pilot is named here path by path; a trained one by this run's own record (the tool's
            # default record is another run's pilot, which it refuses to swap for this one)
            "--pilot-config", ("none" if a.frozen_pilot
                               else ROOT / "checkpoints" / a.pilot_run / "pilot_config.json"),
            "--rrthreads", str(a.rrthreads), "--xmx", a.xmx,
            f"--jvm-flags=-Daz.xexpand={a.x_expand}"
            + f" -Daz.buildfixedlands={a.fixed_lands}"
            + "".join(" " + f for f in build_decode_flags(a, dump_dir))
            + (f" {a.pilot_play_flags}" if a.pilot_play_flags else "")
            # after the tool's own -Daz.pilotmatrix, so it is the one the JVM keeps
            + (f" -Daz.pilotmatrix={Path(a.frozen_pilot_matrix).as_posix()}" if a.frozen_pilot else "")
            + (f" {extra_jvm}" if extra_jvm else ""),
            "--pilot-solver-value", solver_value_for(a),
            *(["--pilot-mull-head", a.mull_head] if a.mull_head else []),
            "--matrix", pilot_matrix_for(a), "--card-index", pilot_index_for(a),
            *(["--opp-prior", opp_prior_path(a)] if _uni(a) else [])]


BUNDLE_SETTING = re.compile(r"az\.(build\w+)=([^$]+)$")


def bundle_settings(bundle: Path) -> list[str]:
    """A served bundle's build SETTINGS as JVM flags (the forced shape pass, the spell re-query, the fixed land count):
    its stack.json settings, or the az.build* lines of a bundle written before them. Its files are the stack's
    (agent_bundle.stack_from_bundle)."""
    flags = []
    for line in (bundle / "azagent.properties").read_text(encoding="utf-8").splitlines():
        m = BUNDLE_SETTING.match(line.strip())
        if m:
            flags.append(f"-Daz.{m.group(1)}={m.group(2)}")
    man = bundle / ab.STACK_MANIFEST
    if man.exists():
        for k, v in json.loads(man.read_text(encoding="utf-8")).get("settings", {}).items():
            flags.append(f"-Daz.{k}={v}")
    return flags


def pairs_table(a) -> Path | None:
    """The run's published pair table (pair_values.tsv + pair_rates.tsv, tools/pair_values), or None when it has none."""
    t = a.work / "pairs" / "table"
    return t if (t / "pair_values.tsv").is_file() and (t / "pair_rates.tsv").is_file() else None


def partners_table(a) -> Path | None:
    """The run's published partner table (build_partners.tsv, tools/partner_lift), or None when it has none."""
    t = a.work / "partners" / "table" / "build_partners.tsv"
    return t if t.is_file() else None


def partners_fit(a, out: Path, drawn: list, roots: list) -> dict:
    """*** THE BUILDER'S PARTNER TERM, ON THE PAIR FIT'S GAMES. *** Each card's partner classes (tools/partner_classes:
    its own effect's filters by Forge's matcher, and the cards that make the events it cares about) are read once per
    run, since the universe is fixed; the slopes (tools/partner_lift: the first partner and each further one in the
    deck, net of their being drawn) are refit with the pair table, on the same games, and published into the run's
    stack. Resumes: a fit whose build_partners.tsv is on disk is published as it is."""
    classes = a.work / "partners" / "classes"
    if not (classes / "partner_events.tsv").is_file() or not (classes / "partner_members.tsv").is_file():
        run([PY, "-m", "tools.partner_classes", "--universe-dir", universe_path(a).parent, "--out", classes,
             *(["--dump", a.partners_dump] if a.partners_dump else [])], log=classes.parent / "partner_classes.out")
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "build_partners.tsv").is_file():
        run([PY, "-m", "tools.partner_lift", "--partners", classes, "--out", out / "partner_lift.tsv",
             "--build-table", out / "build_partners.tsv.writing", "--turn", str(a.pairs_turn),
             "--deck-roots", ";".join(str(r) for r in roots), *drawn], log=out / "partner_lift.out")
        ab.replace_retry(out / "build_partners.tsv.writing", out / "build_partners.tsv")
    pub = a.work / "partners" / "table"
    pub.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "build_partners.tsv", pub / "build_partners.tsv.writing")
    ab.replace_retry(pub / "build_partners.tsv.writing", pub / "build_partners.tsv")
    rows = (out / "build_partners.tsv").read_text(encoding="utf-8").count("\n") - 1
    return {"partners_fit": str(out), "partner_classes": rows}


def pairs_fit(a, out: Path, kept: list[Path], values: Path, plant: float | None = None) -> dict:
    """Refit the pair table on the base collection plus every kept generation, rates from the newest
    --pairs-rate-gens kept generations, and publish it as the run's table. Resumes: a fit whose pair_values.json is
    on disk is published as it is, not run again. `plant`: the planted check's pp (default --pairs-plant; 0 = none)."""
    out.mkdir(parents=True, exist_ok=True)
    prev = pairs_table(a)
    # *** THE BASE COLLECTION PHASES OUT AS THE LOOP'S OWN GAMES ARRIVE. *** It was played by an earlier system and its
    # tables record no land copies, so a pair's value from it partly describes how that system played the two cards;
    # it is kept only while the kept generations hold fewer seat-games than it does.
    import glob as _glob
    import numpy as np
    base_files = sorted({f for pat in a.pairs_base for f in _glob.glob(pat)})
    n_base = sum(int(np.load(f, allow_pickle=True)["won"].shape[0]) for f in base_files)
    n_kept = sum(int(np.load(str(k.with_suffix(".npz")), allow_pickle=True)["won"].shape[0]) for k in kept
                 if k.with_suffix(".npz").exists())
    use_base = n_kept < n_base
    # *** A CARD THE ENGINE NOW PLAYS DIFFERENTLY: ITS PAIRS FROM ITS NEW GAMES ONLY. *** <work>/pairs/since.tsv names it
    # with the first generation of its new play (pair_drawn_value.read_since); its older games stay on disk
    since_file = a.work / "pairs" / "since.tsv"
    since = ["--since", since_file] if since_file.is_file() else []
    if not (out / "pair_values.json").exists():
        drawn = (list(a.pairs_base) if use_base else []) + [str(k.with_suffix(".npz")) for k in kept]
        if not drawn:
            raise SystemExit("the pair fit has nothing to measure: no base collection and no kept generation")
        roots = (list(a.pairs_base_decks) if use_base else []) + [str(a.work / "pairs")]
        run([PY, "-m", "tools.pair_drawn_value", "--drawn", *drawn, "--decks", *roots, "--out", out / "pair_drawn_value",
             "--turn", str(a.pairs_turn), *since], log=out / "pair_drawn_value.out")
        recent = kept[-a.pairs_rate_gens:] if kept else []
        pools = [str(k / "dump" / "*.deck.txt") for k in recent] or list(a.pairs_base_pools)
        if not pools:
            raise SystemExit("the pair fit has no pools for its rates: no kept generation and no --pairs-base-pools")
        run([PY, "-m", "tools.pair_values", "--pairs", out / "pair_drawn_value.tsv",
             "--pair-colours", out / "pair_drawn_value.colours.tsv", "--drawn", *drawn,
             "--decks", *roots, "--pools", *pools, "--values", values, "--edition", a.pairs_edition or a.block,
             "--turn", str(a.pairs_turn), "--plant", str(a.pairs_plant if plant is None else plant),
             *(["--previous", prev / "pair_values.tsv"] if prev else []), *since, "--out", out], log=out / "pair_values.out")
    meta = json.loads((out / "pair_values.json").read_text(encoding="utf-8"))
    # publish whole: both files into a fresh directory, then swapped in, so a stack never pairs one table's values with
    # another's rates
    pub = a.work / "pairs" / "table"
    tmp = pub.with_name("table.writing")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for f in ("pair_values.tsv", "pair_rates.tsv", "pair_colours.tsv", "pair_values.json"):
        if f != "pair_colours.tsv" or (out / f).is_file():    # a fit from before the colour rows has none
            shutil.copyfile(out / f, tmp / f)
    if pub.exists():
        shutil.rmtree(pub)
    ab.replace_retry(tmp, pub)
    from tools.pair_drawn_value import read_since
    partners = {}
    if a.partners:
        # the pair fit's own games (base while it outweighs the kept generations), so the two terms describe one corpus
        drawn = (list(a.pairs_base) if use_base else []) + [str(k.with_suffix(".npz")) for k in kept]
        roots = (list(a.pairs_base_decks) if use_base else []) + [str(a.work / "pairs")]
        partners = partners_fit(a, out / "partners", drawn, roots)
    return {**partners, "fit": str(out), "since": read_since(since_file), "base_used": use_base, "base_seat_games": n_base,
            "kept_seat_games": n_kept,
            "seat_games": meta.get("seat_games"), "measured_pairs": meta.get("measured_pairs"),
            "calibration": meta.get("calibration"), "planted": meta.get("planted"), "moved": meta.get("moved")}


def pairs_step(a, g: int, gdir: Path) -> dict | None:
    """*** THE PAIR TABLE LEARNS AS THE LOOP PLAYS. *** Every generation keeps its draft chunks' base games (their draw
    logs, decks and pools) under <work>/pairs, out of the generation cleanup's reach, and every --pairs-every
    generations the table is refit on the base collection and all of them and published into the next generation's
    stack. ALL of the data, no decay: a pair's bonus is a within-deck contrast the shuffle randomises, whoever drafted
    the deck, so old games stay evidence and only shrink the noise. The RATES (what a typical deck of ours holds, which
    the builder's pair term and the drafter's feature are centred on) come from the newest generations only: they must
    describe the drafter and builder as they are now, and they are what keeps a pairing that becomes routine -- and so
    moves into its cards' wwd -- from being counted twice."""
    if a.pairs_every <= 0:
        return None
    root = a.work / "pairs"
    kept_now = []
    for chunk in sorted(gdir.glob("s[0-9]*")):
        if not (chunk / "draw_log.tsv").exists():
            continue
        facts = chunk / "stack" / "goldfish_facts.tsv"
        from tools.pair_values import keep_chunk
        kept_now.append(str(keep_chunk(chunk, root / f"g{g:03d}_{chunk.name}", facts)))
    out = {"kept": kept_now}
    if (g + 1) % a.pairs_every == 0:
        kept = sorted(p.with_suffix("") for p in root.glob("g[0-9][0-9][0-9]_s*.npz"))
        values = next(iter(sorted(gdir.glob("s[0-9]*/build_values.tsv"))), None)
        if values is None:
            raise SystemExit(f"{gdir}: no chunk build_values.tsv to convert the pair table's units against")
        # *** THE PLANTED CHECK IS A SECOND FULL PAIR MEASUREMENT. *** It proves the pipeline recovers a planted effect
        # and the table does not read it, so it runs on every --pairs-plant-every'th generation, not on all of them
        plant = a.pairs_plant if a.pairs_plant_every > 0 and g % a.pairs_plant_every == 0 else 0.0
        out.update(pairs_fit(a, root / f"fit_g{g:03d}", kept, values, plant))
    return out


def joint_table(a) -> Path | None:
    """The run's published joint-search tables (joint_weights.tsv + cast_value.tsv), or None (the search is off)."""
    t = a.work / "joint" / "table"
    return t if all((t / f).is_file() for f in ("joint_weights.tsv", "cast_value.tsv", "draft_castability.tsv")) else None


def joint_fit(a, out: Path, gens: list[Path], kept: list[Path], facts: Path) -> dict:
    """*** THE JOINT SEARCH'S TABLES AND THE DRAFTER'S CURVE TABLE, FROM OUR OWN NEWEST GAMES. *** Per-cast values
    (tools/cast_value: the published
    wwd over each card's cast rate, and its mean paid mana, from the newest generations' draw logs), every kept chunk
    replayed by the builder's goldfish with them (ManaSim --replay: a cost reducer at its paid cost, so the replay is
    the deck the search scores), the weights fitted on the replays (tools/joint_weights: the card scale, the worth of
    an average draw, and each turn's reach for the drafter's castability input), and the drafter's curve table (ManaSim --castability over every kept deck and lopsided variants of it, fitted
    by tools/draft_castability), then published whole as the run's table. Resumes: a fit whose joint_weights.json is on disk is published as it is."""
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "joint_weights.json").exists():
        # wwd, not wwd + beta x GIH: the joint search moves spells inside the deck's chosen colours, where a card is
        # compared within the deck (card_value_filter.write_build_values)
        wv = a.work / "wwd.tsv"
        run([PY, "-m", "tools.cast_value", "--wwd", wv, *[x for gd in gens for x in ("--gen", gd)],
             "--out", out / "cast_value.tsv"], log=out / "cast_value.out")
        stack = ab.make_stack(out / "replay_stack", {}, goldfish_facts=facts, cast_value=out / "cast_value.tsv")
        (out / "replay").mkdir(exist_ok=True)
        # *** ONLY A CHUNK WITH ITS GAMES IS REPLAYED. *** The replay plays each recorded game again (its kept hand, its
        # draws turn by turn, on the play or the draw), so it needs the chunk's games.tsv and per-game draw log. A chunk
        # folded in from another collection as pair evidence carries only per-deck draws: it is no game record, so it
        # is not replayed (counted below), while its decks still enter the castability fit, which reads decks alone.
        replayable = [k for k in kept if (k / "games.tsv").is_file()]
        if not replayable:
            raise SystemExit(f"joint fit: none of the {len(kept)} kept chunks has a games.tsv to replay")
        print(f"joint fit: replaying {len(replayable)} of {len(kept)} kept chunks; the other {len(kept) - len(replayable)} "
              f"carry no game record (pair evidence only)", flush=True)
        # every replayable chunk in ONE JVM (ManaSim --replay-all: --replay per chunk, Forge started once); each chunk's
        # output resumes on its own
        cmd = jvm.java_cmd("forge.azbridge.ManaSim", [f"-Daz.stack={repo_path(stack)}"], xmx="12g",
                           args=["--replay-all", "10", "12",
                                 *[x for k in replayable
                                   for x in (repo_path(k), repo_path(out / "replay" / f"{k.name}.tsv"))]])
        run(cmd, log=out / "replay" / "replay_all.out", cwd=FORGE)
        run([PY, "-m", "tools.joint_weights", "--cast-value", out / "cast_value.tsv",
             "--replay", str(out / "replay" / "*.tsv"), "--out", out / "joint_weights.json"], log=out / "joint_weights.out")
        # the drafter's curve inputs: the same goldfish over every kept deck and lopsided variants of it, with these
        # weights, then the table fitted on it (tools/draft_castability)
        stack2 = ab.make_stack(out / "castability_stack", {}, goldfish_facts=facts, cast_value=out / "cast_value.tsv",
                               joint_weights=out / "joint_weights.tsv")
        (out / "castability").mkdir(exist_ok=True)
        cmd = jvm.java_cmd("forge.azbridge.ManaSim", [f"-Daz.stack={repo_path(stack2)}"], xmx="12g",
                           args=["--castability-all", "200", "4", "12",
                                 *[x for k in kept
                                   for x in (repo_path(k), repo_path(out / "castability" / f"{k.name}.tsv"))]])
        run(cmd, log=out / "castability" / "castability_all.out", cwd=FORGE)
        run([PY, "-m", "tools.draft_castability",
             *[x for k in kept for x in ("--rows", str(out / "castability" / f"{k.name}.tsv"))],
             "--out", out / "draft_castability.tsv"],
            log=out / "draft_castability.out")
    meta = json.loads((out / "joint_weights.json").read_text(encoding="utf-8"))
    pub = a.work / "joint" / "table"
    tmp = pub.with_name("table.writing")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shutil.copyfile(out / "joint_weights.tsv", tmp / "joint_weights.tsv")
    shutil.copyfile(out / "cast_value.tsv", tmp / "cast_value.tsv")
    shutil.copyfile(out / "draft_castability.tsv", tmp / "draft_castability.tsv")
    if pub.exists():
        shutil.rmtree(pub)
    ab.replace_retry(tmp, pub)
    # *** AN OLDER FIT'S PER-CHUNK OUTPUTS ARE DEAD WEIGHT. *** Every fit replays every kept chunk again, so keeping them
    # all grows the disk with the square of the generations. Only this fit's are read (its resume); the older fits keep
    # their tables, weights and logs.
    for old in sorted(out.parent.glob("fit_g[0-9][0-9][0-9]")):
        if old.name < out.name:
            for sub in ("replay", "castability"):
                shutil.rmtree(old / sub, ignore_errors=True)
    return {"fit": str(out), "replays": sum((k / "games.tsv").is_file() for k in kept), "kept": len(kept),
            "seat_games": meta.get("seat_games"),
            "card_pp": meta.get("card_pp"), "draw": meta.get("draw"), "reach": meta.get("reach")}


def joint_step(a, g: int, gdir: Path) -> dict | None:
    """Every generation (after the value filter has published its wwd): the joint search's tables refit on the newest
    --pairs-rate-gens generations' draw logs (per-cast values describe the current pilot) and every kept chunk's
    replay (the pair step keeps them), and published into the next generation's stack."""
    if not a.joint:
        return None
    gens = [d for d in sorted(a.work.glob("g[0-9][0-9][0-9]")) if d.is_dir() and any(d.glob("s*/draw_log.tsv"))]
    gens = [d for d in gens if int(d.name[1:]) <= g][-a.pairs_rate_gens:]
    kept = sorted(p.with_suffix("") for p in (a.work / "pairs").glob("g[0-9][0-9][0-9]_s*.npz"))
    facts = next(iter(sorted(gdir.glob("s[0-9]*/stack/goldfish_facts.tsv"))), None)
    if not gens or not kept or facts is None:
        return {"skipped": "no generation draw logs, kept chunks or goldfish facts yet"}
    return joint_fit(a, a.work / "joint" / f"fit_g{g:03d}", gens, kept, facts)


def run_stack(a, table_dir: Path) -> Path:
    """This run's stack for a JVM that builds decks, at <table_dir>/stack: the run's own drafter, builders, matrix,
    universe and value table as they stand now, the run's published pair table when it has one (pairs_step), and the
    served bundle's limited mana solver, land facts and pair colour terms. Not the bundle's drafter colour terms or
    residual: the run's drafter is trained without them."""
    if not (a.work / "wwd.tsv").exists():
        raise SystemExit(f"{a.work / 'wwd.tsv'}: the run has no value table for the shape pass to read")
    Path(table_dir).mkdir(parents=True, exist_ok=True)
    tab = cvf.write_build_values(a.work, Path(table_dir) / "build_values.tsv", a.build_swap_min_neff)
    w = a.work.resolve()
    return ab.stack_from_bundle(a.build_bundle, Path(table_dir) / "stack", drafter=w / "drafter_cur.bin",
                                builder_spell=w / "builder_spell_cur.bin", builder_land=w / "builder_land_cur.bin",
                                draft_matrix=matrix_path(a), draft_universe=universe_path(a), build_values=tab,
                                draft_colour_terms=None, residual=None, residual_scale=None,
                                **({"pair_values": pairs_table(a) / "pair_values.tsv",
                                    "pair_rates": pairs_table(a) / "pair_rates.tsv"} if pairs_table(a) else {}),
                                **({"pair_colours": pairs_table(a) / "pair_colours.tsv"}
                                   if pairs_table(a) and (pairs_table(a) / "pair_colours.tsv").is_file() else {}),
                                # the builder's partner term (PartnerTerm), refit with the pair table
                                **({"build_partners": partners_table(a)}
                                   if getattr(a, "partners", False) and partners_table(a) else {}),
                                # the drafter's play input (DraftPlayRate): the conditional play tables card_play_rates
                                # refits every generation
                                **({"play_oncolour": a.work / "play_oncolour.tsv", "play_depth": a.work / "play_depth.tsv"}
                                   if all((a.work / f).is_file() for f in ("play_oncolour.tsv", "play_depth.tsv"))
                                   else {}),
                                # the drafter's timing inputs (DraftLateness): each card's ATA and ALSA in our pods,
                                # refit every generation
                                **({"draft_position": a.work / "card_draft_position.tsv"}
                                   if (a.work / "card_draft_position.tsv").is_file() else {}),
                                **({"joint_weights": joint_table(a) / "joint_weights.tsv",
                                    "cast_value": joint_table(a) / "cast_value.tsv",
                                    "draft_castability": joint_table(a) / "draft_castability.tsv"}
                                   if getattr(a, "joint", False) and joint_table(a) else {}))


def bundle_prop(bundle: Path, key: str) -> str | None:
    """One property of a bundle's azagent.properties, else the same setting in its stack.json (a build setting of a
    bundle written since they moved there), or None."""
    for line in (bundle / "azagent.properties").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(key + "="):
            return line.strip().split("=", 1)[1]
    man = bundle / ab.STACK_MANIFEST
    if key.startswith("az.") and man.exists():
        return json.loads(man.read_text(encoding="utf-8")).get("settings", {}).get(key[3:])
    return None


def build_decode_flags(a, table_dir: Path | None = None) -> list[str]:
    """The JVM flags that decide WHAT drafts and builds, for every JVM that builds a deck (the generation's draft step,
    the evals, the opponent seed): this run's stack (run_stack, -Daz.stack) and the served bundle's build settings
    (--build-bundle, bundle_settings), so the run builds as the playtest bots build with its own nets and its own value
    table as it stands now (so a generation's decks follow the values its previous generations folded). A deck the eval
    scores is built as the decks the run trains on were. The spell re-query's queries run batched on the GPU
    (GpuBuilderJ): the same decode, its net evaluated within float tolerance of the CPU net."""
    if table_dir is None:
        raise ValueError("this JVM builds decks and was given no directory for the value table")
    out = [f"-Daz.stack={repo_path(run_stack(a, table_dir))}", *bundle_settings(a.build_bundle)]
    if "-Daz.buildspellrequery=true" in out:
        out.append("-Daz.buildergpu=true")
    return out


def draftplay_cmd(a, g: int, pilot_bin: Path, sdir: Path, pods: int, seed: int, threads: int, xmx: str,
                  rollout_pods: int | None = None, sets: list[str] | None = None) -> list:
    w = a.work.resolve()
    # *** ALL SIX SETS IN ONE JVM: -Daz.sets, which DraftPlay has supported all along. ***
    # Pod i plays set i % n, every pod drafts and builds BEFORE any game, and all six sets' games go
    # into DraftPlay's one shared queue -- so the straggler tail is paid ONCE per generation instead
    # of once per set, and every set's decklists are on disk early rather than spread over the whole step.
    # Each set still gets its OWN corpus pair (Java writes <corpus>/<SET>/), because cand_card indexes
    # into that set's universe.
    multi = bool(sets) and len(sets) > 1
    set_args = ([f"-Daz.sets={','.join(sets)}",
                 f"-Daz.blocks={','.join(BLOCK_OF.get(s, a.block) for s in sets)}"]
                if multi else [f"-Daz.block={a.block}", f"-Daz.set={a.set}"])
    return jvm.java_cmd("forge.azbridge.DraftPlay", [
            f"-Daz.repo={ROOT}", f"-Daz.pods={pods}", f"-Daz.gpp={a.gpp}", *set_args,
            f"-Daz.seed={seed}", f"-Daz.drafttemp={a.draft_temp}",
            f"-Daz.rolloutpods={a.rollout_pods if rollout_pods is None else rollout_pods}",
            "-Daz.draftrollout=1",
            # Best-of-3 in the draft step: the rest of each rollout pod's match after its base game, boarded by the
            # spell net's sideboard head, plus sideboard deviations (DraftRollout.BOARD). Game 1 stays the reward.
            f"-Daz.rolloutboard={1 if a.rollout_board else 0}",
            f"-Daz.buildfixedlands={a.fixed_lands}",
            *build_decode_flags(a, sdir),
            f"-Daz.rolloutkinds={a.kinds}", f"-Daz.threads={threads}", f"-Daz.gamecapsec={a.game_timeout // 1000}",
            f"-Daz.rolloutpicks={a.rollout_picks}",
            # X chosen by 1-ply expansion (XExpand) rather than Forge's affordable maximum: clone,
            # put the spell on the stack with each (X, target), resolve JUST it, value the board
            # with our own head. Clones proven non-mutating. The A/B against Forge's max was NULL
            # (few decisions differed, identical outcomes) -- it is on because it is the correct
            # decision and ours, not because it measured better.
            f"-Daz.xexpand={a.x_expand}",
            # WIN WHEN DRAWN from the draft step's base games too (per shard, base games
            # only -- a replay is a deliberately perturbed deck and would poison the population).
            f"-Daz.drawlog={sdir / 'draw_log.tsv'}",
            # SPELL deviations target win-when-drawn GAPS (DraftRollout.DEV_WWD): the deck's lowest-wwd played spell
            # against its best on-colour benched one. A list element, not a whitespace-split string, so the space in
            # the repo path is safe here.
            *([f"-Daz.devwwd={a.work / 'wwd.tsv'}"] if (a.work / "wwd.tsv").exists() else []),
            # ... and the swap-in is chosen by its UPPER BOUND, wwd + se (DraftRollout.DEV_WWD_SE): a card the builder
            # benches stays thinly measured, and only its upper bound ever makes it the card a replay tests
            *([f"-Daz.devwwdse={a.work / 'wwd_filter.tsv'}"] if (a.work / "wwd_filter.tsv").exists() else []),
            f"-Daz.draftcorpus={sdir / 'd'}", f"-Daz.buildcorpus={sdir / 'b'}",
            f"-Daz.rolloutout={sdir / 'deviations.tsv'}", f"-Daz.dumpdir={sdir / 'dump'}",
            f"-Daz.pilotweights={pilot_bin}", f"-Daz.pilotsolvervalue={solver_value_for(a).resolve()}",
            f"-Daz.cardindex={pilot_index_for(a)}",
            f"-Daz.pilotmatrix={pilot_matrix_for(a)}",
            *([f"-Daz.oppprior={opp_prior_path(a)}"] if _uni(a) else []),
            *([f"-Daz.pilotmullhead={a.mull_head.resolve()}"] if a.mull_head else []),
            # the pilot's own play flags: every JVM the pilot plays in gets them, or it plays as a different agent here
            *a.pilot_play_flags.split()], xmx=xmx, home=FORGE)


def clean_draw_log(path: Path, dedupe: bool = True) -> str:
    """A draw log carried through a resume, made whole. The resumed JVM already cuts it to the rows of the games it
    restored (DrawLog.retain) before playing any, so this is the second line: repeated headers are dropped and, with
    dedupe, only the LAST row per (game, seat) is kept -- the replay's, which is the game the corpus holds. Rows are
    whole lines (DrawLog writes one per seat at game end), so nothing is partial."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return "empty"
    head = lines[0]
    rows = [ln for ln in lines[1:] if ln and ln != head]
    n_in = len(rows)
    if dedupe:
        key = lambda ln: tuple((ln.split("\t") + [""])[:2])
        last = {key(ln): i for i, ln in enumerate(rows)}
        rows = [ln for i, ln in enumerate(rows) if last[key(ln)] == i]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(head + "\n" + "".join(r + "\n" for r in rows), encoding="utf-8")
    ab.replace_retry(tmp, path)
    return f"{len(rows)} rows ({n_in - len(rows)} duplicate rows and {len(lines) - 1 - n_in} repeated headers dropped)"


_RESUME_END, _RESUME_MATCH, _RESUME_DECKS = 0x5A5AF00D, 0x5A5AB003, 0x5A5AD3C5


def drop_resume_games(sdir: Path, games: set[tuple[int, int]]) -> dict:
    """Remove every record of the base games {(pod, gi)} from a draft chunk's resume log, its binary sidecar and its draw
    logs, in place, keeping every other record: a relaunch then replays those games (and the replays paired with them)
    and restores the rest. The sidecar is walked record by record exactly as ResumeLog.loadFulls reads it (big-endian
    DataOutputStream; a record ends with a sentinel), and a torn tail is dropped as loadFulls would drop it."""
    import struct
    out = {"tsv_lines": 0, "bin_records": 0, "draw_rows": 0}
    tsv = sdir / "deviations.tsv.resume.tsv"
    if tsv.exists():
        keep = []
        with open(tsv, encoding="utf-8", newline="") as fh:
            lines = fh.read().splitlines(keepends=True)
        for ln in lines:
            f = ln.split("\t")
            if f[0] in ("b", "p") and len(f) > 2 and f[1].isdigit() and f[2].isdigit() \
                    and (int(f[1]), int(f[2])) in games:
                out["tsv_lines"] += 1
                continue
            keep.append(ln)
        tmp = tsv.with_suffix(".tsv.tmp")
        tmp.write_text("".join(keep), encoding="utf-8", newline="")     # line endings exactly as read
        ab.replace_retry(tmp, tsv)
    binp = sdir / "deviations.tsv.resume.bin"
    if binp.exists():
        b = binp.read_bytes()
        kept = bytearray()
        i = 0
        i32 = lambda at: struct.unpack_from(">i", b, at)[0]
        try:
            while i + 8 <= len(b):
                start = i
                pod, gi = i32(i), i32(i + 4)
                i += 16                                         # pod, gi, winner, turns
                n = i32(i); i += 4 + 8 * max(n, 0)              # fingerprint longs
                for width in (4, 1):                            # decision trace (floats), exposure mask (booleans)
                    rows = i32(i); i += 4
                    for _ in range(max(rows, 0)):
                        rn = i32(i); i += 4 + width * max(rn, 0)
                tag = i32(i); i += 4
                if tag == _RESUME_MATCH:
                    i += 8
                    ulen = struct.unpack_from(">H", b, i)[0]; i += 2 + ulen
                    tag = i32(i); i += 4
                if tag == _RESUME_DECKS:
                    i += 8
                    tag = i32(i); i += 4
                if tag != _RESUME_END:
                    break                                       # torn or corrupt from here on, as loadFulls stops
                if (pod, gi) in games:
                    out["bin_records"] += 1
                else:
                    kept += b[start:i]
        except struct.error:
            pass                                                # a torn final record: dropped, as loadFulls drops it
        tmp = binp.with_suffix(".bin.tmp")
        tmp.write_bytes(bytes(kept))
        ab.replace_retry(tmp, binp)
    for dl in sdir.glob("draw_log.tsv*"):
        if dl.suffix == ".tmp":
            continue
        keep = []
        with open(dl, encoding="utf-8", errors="replace", newline="") as fh:
            lines = fh.read().splitlines(keepends=True)
        for ln in lines:
            gid = ln.split("\t", 1)[0].split("-")
            if len(gid) >= 4 and gid[0] == "ro" and gid[1].isdigit() and gid[3].isdigit() \
                    and (int(gid[1]), int(gid[3])) in games:
                out["draw_rows"] += 1
                continue
            keep.append(ln)
        tmp = dl.with_name(dl.name + ".tmp")
        tmp.write_text("".join(keep), encoding="utf-8", newline="")     # line endings exactly as read
        ab.replace_retry(tmp, dl)
    return out


def crashed_games(sdir: Path, work: Path) -> None:
    """A draft chunk whose games died of an uncaught exception (ForgeRuntime counts them, "UNCAUGHT in thread") is not
    finished, whatever the JVM's exit code: such a game is recorded undecided and the chunk exits normally, so a pilot
    that cannot load in a game thread left a whole generation of undecided games that the loop then trained on.

    *** ONLY THE DEAD GAMES' RECORDS GO. *** A rollout game thread is named for its game (forge-game-ro-<pod>-<a>v<b>-<gi>),
    so every record of each base game whose thread died -- its result, its sidecar record, the replay decisions paired
    with it, its draw rows -- is dropped (drop_resume_games) and the rest of the chunk is kept: a relaunch after the fix
    replays those games only. The logs as they were are copied to <work>/_stopped first. A dead thread whose name does not
    name a game leaves no way to tell which records to trust, and then the whole chunk's logs are set aside and it replays
    in full."""
    text = (sdir / "draftplay.log").read_text(errors="replace")
    n = text.count("UNCAUGHT in thread")
    if not n:
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    names = re.findall(r"UNCAUGHT in thread (\S+?):?\s*$", text, flags=re.M)
    games = set()
    for t in names:
        m = re.fullmatch(r"forge-game-ro-(\d+)-\d+v\d+-(\d+)(?:-\w+)?", t)
        if m is None:
            games = None
            break
        games.add((int(m.group(1)), int(m.group(2))))
    logs = list(sdir.glob("deviations.tsv.resume.*")) + list(sdir.glob("draw_log.tsv*"))
    if games and len(names) == n:
        backup = work / "_stopped" / f"crashed_{stamp}_{sdir.parent.name}_{sdir.name}"
        backup.mkdir(parents=True, exist_ok=True)
        for f in logs:
            shutil.copy2(f, backup / f.name)
        dropped = drop_resume_games(sdir, games)
        raise SystemExit(f"DraftPlay chunk {sdir.name}: {n} game thread(s) died of an uncaught exception (games "
                         f"{sorted(games)}); see {sdir}/draftplay.log. Only their records were dropped ({dropped}; the "
                         f"logs as they were are in {backup}); fix the cause, and a relaunch replays those games and "
                         f"keeps the rest of the chunk.")
    for f in logs:
        set_aside(f, work, f"crashed_{stamp}_{sdir.parent.name}_{sdir.name}_{f.name}")
    raise SystemExit(f"DraftPlay chunk {sdir.name}: {n} game thread(s) died of an uncaught exception; see "
                     f"{sdir}/draftplay.log. A dead thread names no game, so its resume and draw logs are set aside "
                     f"under {work / '_stopped'}; fix the cause, and a relaunch replays the chunk.")


def merge_corpus(parts: list[tuple[Path, int]], out: Path) -> int:
    """Concatenate DraftPlay corpora (draft or build) column by column, shard order, the `pod` column offset.

    Every ragged column is stored FLAT beside a per-row count (cand_card / n_cand, seen_card / seen_nnz, pool_card /
    pool_nnz, deck_card / deck_nnz), so concatenating each column in the same shard order is the whole merge."""
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    cols = sorted(p.stem for p in parts[0][0].glob("*.npy"))
    for c in cols:
        arrs = []
        for d, off in parts:
            x = np.load(d / f"{c}.npy")
            arrs.append(x + off if c == "pod" else x)
        np.save(out / f"{c}.npy", np.concatenate(arrs))
    fmt = json.loads((parts[0][0] / "format.json").read_text())
    fmt["shards"] = [str(d) for d, _ in parts]
    (out / "format.json").write_text(json.dumps(fmt, indent=1))
    return len(np.load(out / "pod.npy", mmap_mode="r"))


def draftplay(a, g: int, pilot_bin: Path, gdir: Path, pods: int | None = None,
              seed_salt: int = 0, rollout_pods: int | None = None,
              sets: list[str] | None = None) -> dict:
    """Step 1: one DraftPlay generation in rollout mode, our pilot on every seat.

    ONE JVM x --shard-threads BY DEFAULT (--shards 1). Threads in one JVM share the pilot's weights and
    beat many single-threaded JVMs. That was only safe once the concurrency race was fixed: Forge's
    Match.prepareAllZones rewound a JVM-global trigger id counter at every game start, so concurrent
    games minted colliding trigger ids and silently lost triggers. patch-src Trigger.java makes the
    counter per game; self-swap replays are identical at 12 threads, our pilot included.
    --shards > 1 still works (disjoint pods, own seed each; corpora, deviations and dumps merged, pod ids offset)."""
    # *** SEQUENTIAL, RESUMABLE CHUNKS (--draft-chunks): resumability lets a speed fix land mid-generation. ***
    # The draft step is most of a generation, and a kill used to lose all of it, so installing
    # a speed fix meant waiting for a boundary. Each chunk is a disjoint set of pods in its own s<i> dir with its own
    # seed, and a chunk that finished leaves chunk_done.json: a restart replays only what is missing, so the most a
    # kill costs is one chunk. --shards > 1 still runs chunks CONCURRENTLY (contention makes that worse, default 1).
    # `pods` overrides a.pods so ONE generation can call this once per set with its own share, and
    # `seed_salt` keeps the sets' deals independent -- without it every set would draft on the same
    # base seed and the six corpora would share their shuffle, which is a hidden correlation across
    # exactly the axis the outcome step averages over.
    npods = a.pods if pods is None else pods
    k = max(1, min(max(a.shards, a.draft_chunks), npods))
    per = [npods // k + (1 if i < npods % k else 0) for i in range(k)]
    offs = [sum(per[:i]) for i in range(k)]
    base_seed = a.seed + g * 1_000_003 + seed_salt * 15_485_863
    t0 = time.time()
    parallel = a.shards > 1
    # A chunk gets only ITS SHARE of the global first --rollout-pods pods; -Daz.rolloutpods is per JVM, so passing
    # the global number would give every chunk its own 16 deviation pods and multiply the replay work.
    # ... and `rollout_pods` is scaled per SET for the same reason as `pods`: it is the count of
    # pods that get deviations, so passing the global number to each of six per-set calls would
    # multiply the replay work sixfold.
    nroll = a.rollout_pods if rollout_pods is None else rollout_pods
    rp = [max(0, min(per[i], nroll - offs[i])) for i in range(k)]
    procs = []
    done_dirs = []
    for i in range(k):
        sdir = gdir / f"s{i}"
        if (sdir / "chunk_done.json").exists() and (sdir / "deviations.tsv").exists():
            print(f"gen {g}: chunk {i} already done ({per[i]} pods) -- reusing", flush=True)
            done_dirs.append(sdir)
            continue
        # *** THE RESUME LOG IS CARRIED; THE REST IS SET ASIDE, NEVER DELETED. *** Java records every finished game
        # to deviations.tsv.resume.tsv (ResumeLog) so a killed draft step replays only what it was holding. The rest
        # of the dir -- partial corpora, a half-written dump -- cannot be resumed and does not belong in the new
        # chunk, so it is moved to <work>/_stopped/ (set_aside); purging it is the user's decision.
        keep = {p.name: p.read_bytes() for p in sdir.glob("deviations.tsv.resume.*")} if sdir.exists() else {}
        if keep:                     # the draw rows of the games that will not replay: beside ANY resume log (bin or tsv)
            keep.update({p.name: p.read_bytes() for p in sdir.glob("draw_log.tsv*")})
        if sdir.exists():
            moved = set_aside(sdir, a.work, "g%03d_%s_%s" % (g, time.strftime("%Y%m%d_%H%M%S"),
                                                             "_".join(sdir.relative_to(gdir).parts)))
            print(f"gen {g}: the unfinished chunk {sdir.relative_to(gdir)} set aside in {moved}", flush=True)
        sdir.mkdir(parents=True)
        for name, blob in keep.items():
            (sdir / name).write_bytes(blob)
        if keep:
            tsv = keep.get("deviations.tsv.resume.tsv", b"")
            print("gen %d: resuming the draft step from %d recorded games (%s)"
                  % (g, sum(1 for ln in tsv.split(b"\n") if ln[:2] == b"b\t"),
                     ", ".join("%s %.1f MB" % (n.rsplit(".", 1)[-1], len(b) / 1e6) for n, b in sorted(keep.items()))),
                  flush=True)
        cmd = [str(c) for c in draftplay_cmd(a, g, pilot_bin, sdir, per[i], base_seed + i * 104_729_011,
                                             a.shard_threads if parallel else a.rrthreads,
                                             a.shard_xmx if parallel else a.xmx, rp[i], sets)]
        f = open(sdir / "draftplay.log", "w", encoding="utf-8", errors="replace")
        p = subprocess.Popen(cmd, cwd=str(FORGE), stdout=f, stderr=subprocess.STDOUT)
        if parallel:
            procs.append((p, f, sdir))
            continue
        rc = p.wait()
        f.close()
        if rc != 0 or not (sdir / "deviations.tsv").exists():
            raise SystemExit(f"DraftPlay chunk {i} failed (exit {rc}); see {sdir}/draftplay.log")
        crashed_games(sdir, a.work)
        if "draw_log.tsv" in keep:
            print(f"gen {g}: chunk {i} draw log carried through the resume: {clean_draw_log(sdir / 'draw_log.tsv')}",
                  flush=True)
            if (sdir / "draw_log.tsv.post").exists():
                clean_draw_log(sdir / "draw_log.tsv.post", dedupe=False)
        (sdir / "chunk_done.json").write_text(json.dumps({"pods": per[i], "pod_offset": offs[i],
                                                          "rollout_pods": rp[i], "seconds": round(time.time() - t0, 1)}))
        (sdir / "deviations.tsv.resume.tsv").unlink(missing_ok=True)
        done_dirs.append(sdir)
    bad = []
    for p, f, sdir in procs:
        rc = p.wait()
        f.close()
        if rc != 0 or not (sdir / "deviations.tsv").exists():
            bad.append(f"{sdir.name} (exit {rc})")
        elif (sdir / "draftplay.log").read_text(errors="replace").count("UNCAUGHT in thread"):
            try:
                crashed_games(sdir, a.work)
            except SystemExit as e:
                bad.append(f"{sdir.name} ({e})")
        else:
            (sdir / "chunk_done.json").write_text(json.dumps({"pods": 0, "pod_offset": 0, "rollout_pods": 0}))
            done_dirs.append(sdir)
    if bad:
        raise SystemExit(f"DraftPlay shard(s) failed: {', '.join(bad)}; see {gdir}/s*/draftplay.log")
    procs = [(None, None, d) for d in sorted(done_dirs, key=lambda d: int(d.name[1:]))]
    out = {"seconds": round(time.time() - t0, 1), "shards": k, "deviations": 0, "replays": 0, "identical": 0,
           "undecided": 0, "informative": 0}
    kinds = {}
    for _, _, sdir in procs:
        text = (sdir / "draftplay.log").read_text(errors="replace")
        m = re.search(r"ROLLOUT deviations: (\d+) \((.*?)\)", text)
        if m:
            out["deviations"] += int(m.group(1))
            for kv in m.group(2).strip("{}").split(","):
                if "=" in kv:
                    kk, vv = kv.split("=")
                    kinds[kk.strip()] = kinds.get(kk.strip(), 0) + int(vv)
        m = re.search(r"ROLLOUT replays: (\d+) games, (\d+) identical to base \(uninformative\), (\d+) undecided, "
                      r"(\d+) informative pairs", text)
        if m:
            for key, grp in (("replays", 1), ("identical", 2), ("undecided", 3), ("informative", 4)):
                out[key] += int(m.group(grp))
    out["by_kind"] = "{" + ", ".join(f"{kk}={vv}" for kk, vv in sorted(kinds.items())) + "}"
    # ---- merge: corpora (pod offset), deviations (pod offset), dumps (pod renamed) ----
    sd = [(sdir, offs[i]) for i, (_, _, sdir) in enumerate(procs)]
    if sets and len(sets) > 1:
        _merge_multiset(gdir, sd, sets)
        return out
    for sub in ("d", "b"):
        shutil.rmtree(gdir / sub, ignore_errors=True)
        merge_corpus([(s / sub, off) for s, off in sd], gdir / sub)
    lines = []
    for s, off in sd:
        rows = (s / "deviations.tsv").read_text(encoding="utf-8").splitlines()
        if not lines:
            lines.append(rows[0])
        for r in rows[1:]:
            c = r.split("\t")
            c[1] = str(int(c[1]) + off)
            lines.append("\t".join(c))
    (gdir / "deviations.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump = gdir / "dump"
    shutil.rmtree(dump, ignore_errors=True)
    dump.mkdir()
    for s, off in sd:
        for f in (s / "dump").glob("pod*_seat*.deck.txt"):
            m = re.match(r"pod(\d+)_seat(\d+)\.deck\.txt", f.name)
            shutil.copyfile(f, dump / f"pod{int(m.group(1)) + off}_seat{m.group(2)}.deck.txt")
    return out


def _merge_multiset(gdir: Path, sd: list[tuple[Path, int]], sets: list[str]) -> None:
    """Fan a single multi-set DraftPlay run back out into the per-set layout everything downstream reads.

    *** THE SET IS THE POD INDEX, NOT A RECORDED FIELD. *** DraftPlay gives pod i set `i % n`, so the
    shared artifacts -- the dump dir and deviations.tsv, which one JVM writes for all six sets -- split
    deterministically on `pod % n`. The corpora need no such rule: Java already writes each set's pair
    into <corpus>/<SET>/, because cand_card indexes into that set's universe and a merged corpus would
    be silently wrong (M10 has 229 cards, M15 has 249).

    Pod ids stay GLOBAL rather than being renumbered per set. They are still unique and still ordered;
    every consumer groups by pod (`np.unique`) rather than assuming 0..m-1, and renumbering would break
    the correspondence with the dump filenames and the deviation rows that carry the same id.
    """
    n = len(sets)
    for idx, st in enumerate(sets):
        sub = gdir / st
        for part in ("d", "b"):
            shutil.rmtree(sub / part, ignore_errors=True)
            merge_corpus([(s / part / st, off) for s, off in sd], sub / part)
        lines = []
        for s, off in sd:
            rows = (s / "deviations.tsv").read_text(encoding="utf-8").splitlines()
            if not lines and rows:
                lines.append(rows[0])
            for r in rows[1:]:
                c = r.split("\t")
                if (int(c[1]) + off) % n == idx:
                    c[1] = str(int(c[1]) + off)
                    lines.append("\t".join(c))
        (sub / "deviations.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        dump = sub / "dump"
        shutil.rmtree(dump, ignore_errors=True)
        dump.mkdir(parents=True)
        for s, off in sd:
            for f in (s / "dump").glob("pod*_seat*.deck.txt"):
                m = re.match(r"pod(\d+)_seat(\d+)\.deck\.txt", f.name)
                pod = int(m.group(1)) + off
                if pod % n == idx:
                    shutil.copyfile(f, dump / f"pod{pod}_seat{m.group(2)}.deck.txt")


def deck_readout(a, gdir: Path) -> dict:
    """The generation's GREEDY decks: lands and the top-2 colour share (the user reads this first), from the base
    build corpus -- tools/draft_rnad_loop.deck_health, the same readout the outcome-gradient loop journals."""
    from tools.draft_rnad_loop import attach_pips, deck_health
    from tools.draft_state import load_universe
    u = attach_pips(load_universe(universe_path(a), matrix_path(a))[a.set],
                    ROOT / "data" / "catalog.json")
    h = deck_health(gdir / "b", u, u.n_cards)
    h.update(deck_stats(gdir / "dump"))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()}


_CARD_INFO = None


def deck_stats(dump: Path) -> dict:
    """Mean creatures, colours and non-land mana value of the generation's decks (from the dumps). Controlling
    each for the others, creatures raise win share and colours lower it -- the biggest levers on deck
    quality once the land count is fixed."""
    import re
    global _CARD_INFO
    if _CARD_INFO is None:
        cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
        items = cat.items() if isinstance(cat, dict) else [(c.get("name"), c) for c in cat]
        _CARD_INFO = {}
        for k, c in items:
            if isinstance(c, dict):
                seg = c.get("segment", "").split("|")
                cost = seg[0] if seg else ""
                typ = seg[1] if len(seg) > 1 else ""
                cmc = sum(int(x) for x in re.findall(r"\d+", cost)) + len(re.findall(r"\{[WUBRG]\}", cost))
                _CARD_INFO[c.get("name", k)] = (cmc, "Creature" in typ, "Land" in typ,
                                                frozenset(re.findall(r"\{([WUBRG])\}", cost)))
    # *** colours_mean CANNOT TELL A SPLASH FROM A PILE, AND THE PILE IS THE FAILURE MODE. ***
    # The mean can rise while deck-building gets BETTER -- mono decks becoming two-colour and third
    # colours getting TIGHTER (one or two cards). A solid two-colour base plus a deliberate
    # one-card splash is correct limited play and it pushes the mean up. What a pile looks like is
    # a colour reaching FIVE-PLUS cards, or a fourth colour appearing at all -- so count those.
    cr, co, mv = [], [], []
    piles = 0          # decks with >=3 colours at >=5 cards each
    wide = 0           # decks with >=4 colours present at all
    for f in dump.glob("pod*_seat*.deck.txt"):
        c_cr, cols, mvs = 0, set(), []
        per_colour: dict[str, int] = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(\d+)\s+(.+?)\s*(\|.*)?$", line.strip())
            if not m or line.startswith("#"):
                continue
            info = _CARD_INFO.get(m.group(2))
            if info is None or info[2] or m.group(2) in ("Plains", "Island", "Swamp", "Mountain", "Forest"):
                continue
            n = int(m.group(1))
            c_cr += n * info[1]
            cols |= info[3]
            for x in info[3]:
                per_colour[x] = per_colour.get(x, 0) + n
            mvs += [info[0]] * n
        if mvs:
            cr.append(c_cr)
            co.append(len(cols))
            mv.append(sum(mvs) / len(mvs))
            if sum(1 for v in per_colour.values() if v >= 5) >= 3:
                piles += 1
            if len(cols) >= 4:
                wide += 1
    if not cr:
        return {}
    return {"creatures_mean": sum(cr) / len(cr), "colours_mean": sum(co) / len(co),
            "spell_mv_mean": sum(mv) / len(mv),
            # The guards that actually distinguish a splash from a pile. A climb in EITHER is the
            # five-colour pile returning.
            "piles": piles, "wide": wide, "decks": len(cr)}


def solver_value_for(a) -> Path:
    """The combat solver's value head: the newest refit ONLY while refitting, else the one passed in.

    *** A RESTART MUST BE ABLE TO GO BACK TO THE FROZEN HEAD, not the one training biased. *** This used to take the newest solver_value_gNNN.bin
    whenever one existed, so once any generation had refit, every later run silently kept the refit head --
    --no-solver-refit turned the refitting off and changed nothing about which head was used.
    """
    if not getattr(a, "solver_refit", False):
        return a.solver_value
    fits = sorted((ROOT / "checkpoints" / a.pilot_run).glob("solver_value_g[0-9][0-9][0-9].bin"))
    return fits[-1] if fits else a.solver_value


def stash_decks(a, g: int, gdir: Path) -> int:
    """Copy this generation's pod decks into <work>/opp_decks/g<NNN>/, which generation pruning does not touch.

    The opponent prior is built from them (refresh_opp_prior), and it must be able to reach three generations back
    while the loop keeps only --keep-gens generation directories.
    """
    src = gdir / "s0" / "dump"
    dst = a.work / "opp_decks" / f"g{g:03d}"
    n = 0
    if src.exists():
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("pod*_seat*.deck.txt"):
            shutil.copy2(f, dst / f.name)
            n += 1
    return n


def refresh_opp_prior(a, g: int) -> str:
    """Rebuild data/az/opp_prior.tsv -- the decks the honest opponent estimate conditions on -- from generations
    g-3..g-1, before generation g plays.

    *** NEVER FROM GENERATION g ITSELF. *** Generation g's games are played with generation g's decks; a prior holding
    them lets the likelihood mixture lock onto the opponent's actual list, which is the leak the estimate replaces.
    """
    store = a.work / "opp_decks"
    gens = [x for x in (g - 3, g - 2, g - 1) if (store / f"g{x:03d}").exists()]
    if not gens:
        return f"no stored decks for g{g - 3}..g{g - 1}; the prior on disk is kept"
    out = opp_prior_path(a)
    rc = run([PY, "-m", "tools.export_opp_prior", "--work", a.work, "--store", store,
              f"--gens={','.join(str(x) for x in gens)}", "--out", out, f"--sets={a.sets}"],
             log=a.work / "opp_prior.log", check=False)
    return f"gens {gens} -> {out.name}" if rc == 0 else f"FAILED (rc {rc}); the prior on disk is kept"


def run_draft_only(cmd: list, sdir: Path, what: str) -> int:
    """Run a draft-only DraftPlay command (no games) with its log at sdir/draftplay.log; 0 once it printed its total.

    The decks are the whole product: once DraftPlay has printed its total, the JVM gets a minute to exit and is then
    stopped -- a JVM held open by a lingering thread after its work was done once stalled the run here."""
    log = sdir / "draftplay.log"
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(FORGE), stdout=f, stderr=subprocess.STDOUT)
        done_at = None
        while p.poll() is None:
            time.sleep(5)
            if done_at is None and re.search(r"^total [0-9.]+ s$", log.read_text(errors="replace"), re.M):
                done_at = time.time()
            if done_at is not None and time.time() - done_at > 60:
                p.kill()
                p.wait()
                print(f"{what}: DraftPlay finished but did not exit; stopped", flush=True)
                break
    return 0 if done_at is not None else p.returncode


def seed_opp_decks(a) -> str:
    """A run with its own universe and no history has no decks for generation 0's opponent prior (a limited run read
    the shared one). Its seed: --opp-seed-pods pods drafted and built by the starting nets, no games, stored as
    generation -1 of the prior's store, so generations 0..2 condition on them alongside their own predecessors and they
    have aged out by generation 3. Never generation 0's own decks: that is the leak the estimate replaces."""
    dst = a.work / "opp_decks" / f"g{-1:03d}"
    if dst.exists() and any(dst.glob("pod*_seat*.deck.txt")):
        return f"seed decks already in {dst}"
    sdir = a.work / "opp_seed"
    if sdir.exists():
        set_aside(sdir, a.work, "opp_seed_" + time.strftime("%Y%m%d_%H%M%S"))
    sdir.mkdir(parents=True)
    w = a.work.resolve()
    cmd = jvm.java_cmd("forge.azbridge.DraftPlay", [
           f"-Daz.repo={ROOT}", f"-Daz.pods={a.opp_seed_pods}", "-Daz.gpp=0",
           # draft and build only: no rollout deviations (DraftRollout is on by default and re-drafts pods for them)
           "-Daz.draftrollout=false", "-Daz.rolloutpods=0", f"-Daz.threads={a.rrthreads}",
           f"-Daz.block={a.block}", f"-Daz.set={a.set}", f"-Daz.seed={a.seed - 1}",
           f"-Daz.drafttemp={a.draft_temp}",
           f"-Daz.buildfixedlands={a.fixed_lands}",
           *build_decode_flags(a, sdir),
           f"-Daz.cardindex={pilot_index_for(a)}",
           f"-Daz.dumpdir={sdir / 'dump'}"], xmx=a.xmx, home=FORGE)
    rc = run_draft_only(cmd, sdir, "opponent seed")
    decks = sorted((sdir / "dump").glob("pod*_seat*.deck.txt"))
    if rc != 0 or not decks:
        raise SystemExit(f"opponent seed draft failed (exit {rc}, {len(decks)} decks); see {sdir}/draftplay.log")
    crashed_games(sdir, a.work)
    dst.mkdir(parents=True, exist_ok=True)
    for d in decks:
        shutil.copy2(d, dst / d.name)
    return f"{len(decks)} seed decks from {a.opp_seed_pods} pods -> {dst}"


def pilot_step(a, g: int, gdir: Path, dumps=None) -> dict:
    """Step 2: play rollouts on this generation's decks -- one rnad_loop generation, resuming its journal.

    `dumps` is every set's deck dump for this generation. limited_decklist takes several dump dirs and
    pairs WITHIN pod, so a multi-set generation's pilot plays each set's decks against their own pod --
    never an M10 deck against an M13 one, which is not a matchup any draft produces.
    """
    name = decklist_name(a, g)
    dump_dirs = [gdir / "dump"] if not dumps else list(dumps)
    run([PY, "tools/limited_decklist.py", *dump_dirs, "--name", name, "--seats", "all", "--seed", str(g),
         "--card-index", index_path(a)], log=gdir / "decklist.log")
    decks = (ROOT / "data" / "az" / "limited" / name / "decklist.txt").resolve()
    # ONE more generation than the pilot run HAS (not g + 1): with --pilot-every > 1 the two counts diverge, and
    # rnad_loop would otherwise run every missing generation in one call.
    done = len(list((ROOT / "checkpoints" / a.pilot_run).glob("gen[0-9][0-9][0-9].bin")))
    # The FINISHED board of every game, one row per seat, in its own corpus. No value head has ever
    # seen a terminal state -- the game ends by state-based action before a decision can be recorded
    # there -- so the head has no representation of the absorbing boundary and scored a WON board as
    # losing. Kept OUT of the pilot's corpus: those rows have no decision, and a policy
    # trainer that saw one would take a log-softmax over an empty candidate set.
    # The pilot plays the same way the draft step does: X is ours there too. No spaces in this flag,
    # so rnad_loop's whitespace split is safe (unlike the terminal-corpus path below).
    flags = [x for x in (a.pilot_play_flags, a.pilot_jvm_flags) if x]
    flags.append(f"-Daz.xexpand={a.x_expand}")
    if _uni(a):
        # the pilot reads the run's own matrix and prior, through the junction (rnad_loop splits these on whitespace)
        flags += [f"-Daz.matrix={repo_path(pilot_matrix_for(a))}", f"-Daz.cardindex={repo_path(pilot_index_for(a))}",
                  f"-Daz.oppprior={repo_path(opp_prior_path(a))}"]
    pilot_mx = []
    if a.frozen_draft:
        # The pilot reads ITS OWN card matrix, not the drafter's: the bundle ships the two apart (card_matrix.bin is the
        # pilot's, draft_matrix.bin the drafter's), and the opponent prior it serves with. rnad_loop's --card-matrix
        # carries the matrix to the JVM, the trainer and every export alike.
        pilot_mx = ["--card-matrix", repo_path(a.frozen_draft / "card_matrix.bin"),
                    "--card-index", repo_path(a.frozen_draft / "card_index.txt")]
        flags.append(f"-Daz.oppprior={repo_path(a.frozen_draft / 'opp_prior.tsv')}")
    # The pilot's training phase: PPO is plain on-policy self-play (no rollouts, no reference policy, so eta 0), its
    # critic started from --pilot-ppo-critic-init; without it the step is rnad_loop's rollout training.
    phase = (["--rollouts", "0", "--eta", "0", "--ppo-clip", str(a.pilot_ppo_clip),
              "--ppo-critic-init", a.pilot_ppo_critic_init] if a.pilot_ppo_clip > 0 else [])
    phase += [*(["--epochs", str(a.pilot_epochs)] if a.pilot_epochs else []),
              *(["--lr", str(a.pilot_lr)] if a.pilot_lr else [])]
    if a.terminal_rows:
        # *** THIS PATH MUST NOT CONTAIN A SPACE. *** rnad_loop splits --jvm-flags on whitespace
        # (its own docstring says so), and the repo lives under "Magic AI", so the absolute path
        # became two arguments and the JVM tried to load "AI.data.az.p4.terminal.g040" as a main
        # class -- the whole pilot step failed to start. The junction is the documented workaround.
        tdir = (a.work / "terminal" / ("g%03d" % g)).resolve()
        nospace = Path(str(tdir).replace("\\Magic AI\\", "\\MagicAI\\"))
        if " " in str(nospace):
            print(f"gen {g}: terminal rows OFF -- {tdir} contains a space and rnad_loop splits "
                  f"--jvm-flags on whitespace", flush=True)
        else:
            flags.append(f"-Daz.terminalcorpus={nospace}")
    # WIN WHEN DRAWN: one line per (game, seat) with the result and every card that reached hand.
    # The only per-card signal with enough data to rank cards -- a common reaches hand in far more
    # games a generation than it gets deviations. Biased (good decks draw good cards), so it is the
    # PRIOR that deviations correct, and card_play_rates measures its slope rather than trusting it.
    dlog = Path(str((gdir / "draw_log.tsv").resolve()).replace("\\Magic AI\\", "\\MagicAI\\"))
    if " " not in str(dlog):
        flags.append(f"-Daz.drawlog={dlog}")
    pilot_flags = " ".join(flags)
    cmd = [PY, "tools/rnad_loop.py", "--run", a.pilot_run, "--generations", str(done + 1), "--decks", decks,
           "--games", str(a.pilot_games), "--eval-every", "0", "--no-eval-on-anchor",
           "--solver-value", solver_value_for(a), "--mull-head", a.mull_head or "none",
           *(["--label-net", a.label_net] if a.label_net else []),
           *([f"--jvm-flags={pilot_flags}"] if pilot_flags else []),
           # NOTE: no --keep-corpora here on purpose. rnad_loop now deletes the PREVIOUS generation's corpus
           # rather than the one it just wrote, so the newest always survives for the solver-rank trainer and
           # for diagnosis, with the disk still bounded at two. --keep-corpora would keep every one
           # and is for debugging the encoder, not for this.
           # *** REFIT THE COMBAT SOLVER'S VALUE HEAD, as the gameplay loop does. *** The solver ranks post-combat states with
           # a net regressed on Forge games; without --solver-value-refit it stays frozen at
           # the Forge-fitted head while BOTH its inputs drift -- our decks (colours and creature counts) and our
           # pilot's play. rnad_loop regresses it on each generation's own games plus Forge batches, and resumes
           # from the newest solver_value_gNNN.bin it wrote.
           *(["--solver-value-refit", "--solver-value-forge", a.solver_forge_glob,
              "--solver-value-forge-batches", str(a.solver_forge_batches)] if a.solver_refit else []),
           # confirm_trigger (optional "you may" triggers: policy-owned, never deviated) is always in the keep set, held
           # to the net that played -- so it cannot drift while the shared trunk trains. Mulligans and bottoms belong to
           # the mulligan head, discards from our hand to the value-net solver.
           "--roll-extra=--keep-kl=1.0;--keep-types=confirm_trigger"
           + (f";--matrix={repo_path(matrix_path(a))}" if _uni(a) else ""),
           *([f"--roll-force={a.pilot_roll_force}"] if a.pilot_roll_force is not None else []),
           *pilot_mx, *phase]
    if done == 0:
        cmd += ["--fresh", "--init-from", a.pilot_init]
    t0 = time.time()
    # ONE RETRY. train_rollout can die on "WinError 8: Not enough memory resources" mapping the corpus -- a
    # transient commit peak (the box's commit limit is RAM plus a small pagefile). rnad_loop resumes its own
    # journal, so a retry re-runs only the failed generation. --fresh only on the first attempt of gen 0.
    if run(cmd, log=gdir / "pilot.log", check=False) != 0:
        print(f"gen {g}: pilot step failed (see {gdir / 'pilot.log'}); retrying once in 60 s", flush=True)
        time.sleep(60)
        retry = [c for c in cmd if c not in ("--fresh",)]
        if g == 0 and "--init-from" in retry:
            i = retry.index("--init-from")
            retry = retry[:i] + retry[i + 2:]
        run(retry, log=gdir / "pilot_retry.log")
    # *** WRITE DOWN WHAT THE PILOT ACTUALLY RAN WITH. *** Without this the pilot's configuration was assembled
    # here at launch and recorded nowhere else -- the mulligan head is resolved at runtime ("the newest
    # refresh"), X-expand arrives as a JVM flag -- so every tool outside this loop reproduces it by hand and gets
    # it wrong. tools/pilot_config.py records the settings THE JVM PRINTED in this generation's log plus
    # the paths passed here; the value-corpus collector and eval_vs_forge read it, and a guard refuses any batch
    # whose printed settings differ.
    try:
        from tools import pilot_config
        gen_logs = sorted((ROOT / "logs").glob(f"{a.pilot_run}_g[0-9][0-9][0-9].log"))
        if gen_logs:
            gl = gen_logs[-1]
            fmt = ROOT / "data" / "az" / ("c_" + gl.stem) / "format.json"
            p = pilot_config.write(ROOT / "checkpoints" / a.pilot_run, gl,
                                   {"mull_head": a.mull_head or "none", "solver_value": solver_value_for(a),
                                    "decklist": decks, "weights": pilot_bin_for(a, g + 1),
                                    "x_expand": a.x_expand, "matrix": repo_path(pilot_matrix_for(a)),
                                    "card_index": repo_path(pilot_index_for(a)),
                                    **({"opp_prior": repo_path(opp_prior_path(a))} if _uni(a) else {})},
                                   rc_source=fmt if fmt.exists() else None)
            print(f"gen {g}: pilot config -> {p}", flush=True)
    except Exception as e:                      # a record-keeping aid must never take the loop down
        print(f"gen {g}: pilot config NOT written ({e!r})", flush=True)
    return {"seconds": round(time.time() - t0, 1), "decklist": str(decks)}


def pilot_matrix_for(a) -> Path:
    """The card matrix the pilot reads: the loop's own, which the residual refresh rewrites every generation and the
    pilot is retrained on -- or, for a FROZEN pilot, the matrix it was trained on, held fixed while the loop's moves."""
    return Path(a.frozen_pilot_matrix).resolve() if a.frozen_pilot else matrix_path(a)


def pilot_index_for(a) -> Path:
    """The card index the pilot and the judge are checked against: the loop's own, or, for a FROZEN pilot, the index
    paired with its frozen matrix (card_index.txt beside it). *** A FROZEN PILOT KEEPS ITS OWN INDEX. *** The index's
    signature covers the matrix's shape, so once the loop's matrix gains columns (the GIH columns) its index no longer
    pairs with the frozen matrix, and the pilot's and judge's load refuses it. The rows are the same cards either way,
    so the drafting side, which reads the loop's matrix through its universe, is served by either index."""
    if a.frozen_pilot:
        own = Path(a.frozen_pilot_matrix).resolve().parent / "card_index.txt"
        if not own.exists():
            raise SystemExit(f"--frozen-pilot-matrix {a.frozen_pilot_matrix}: no card_index.txt beside it (the index "
                             f"paired with that matrix)")
        return own
    return index_path(a)


def pilot_bin_for(a, g: int) -> Path:
    """The pilot that plays generation g: the rnad_loop run's gen g-1 export (its init at g == 0), or the frozen one."""
    if a.frozen_pilot:
        return Path(a.frozen_pilot).resolve()
    ck = ROOT / "checkpoints" / a.pilot_run
    have = sorted(ck.glob("gen[0-9][0-9][0-9].bin"))       # the NEWEST export (--pilot-every: not always gen g-1)
    if g > 0 and have:
        return have[-1].resolve()
    init_bin = a.pilot_init.with_suffix(".bin")
    if not init_bin.exists():
        raise SystemExit(f"no exported pilot for generation {g}: {ck}/gen{g - 1:03d}.bin or {init_bin}")
    return init_bin.resolve()


# ---- --frozen-draft: the pilot alone trains, on decks drafted fresh every generation by a served bundle's nets ----

def frozen_bundle_flags(a, stack_dir: Path) -> list[str]:
    """The --frozen-draft bundle's draft stack as DraftPlay flags: the bundle's stack at `stack_dir` (its drafter, two
    builders, draft matrix and universe, value table, limited mana solver, land facts and pair colour terms), its card
    index, and its build settings, so the decks are built as the served bots build them. Not its drafter colour terms
    or residual, which frozen drafts have never read. Paths on the space-free junction."""
    b = a.frozen_draft
    st = ab.stack_from_bundle(b, Path(stack_dir), draft_colour_terms=None, residual=None, residual_scale=None)
    flags = [f"-Daz.stack={repo_path(st)}", f"-Daz.cardindex={repo_path(b / 'card_index.txt')}", *bundle_settings(b)]
    if not any(f.startswith("-Daz.buildfixedlands=") for f in flags):
        flags.append(f"-Daz.buildfixedlands={a.fixed_lands}")
    return flags


def frozen_seed(a, g: int, salt: int) -> int:
    """A draft seed per (run, generation, purpose): the run's own name enters it, so every run drafts new pods, and the
    eval's pods (salt 1) are never the training pods (salt 0)."""
    import zlib
    return (zlib.crc32(a.work.name.encode()) + 104_729 * g + 1_000_003 * salt + a.seed) % 2_000_000_000


def frozen_draft(a, sdir: Path, pods: int, seed: int) -> list[Path]:
    """Draft and build `pods` pods with the frozen bundle -- no games, no deviations -- every set in one JVM (pod i plays
    set i % n), the decks fanned out to sdir/<SET>/dump as the loop's multi-set layout has them (the per-set eval
    breakdown reads the set from that path). Returns the dump dirs. A finished draft (its marker) is kept; an
    unfinished one is set aside and drafted again whole, as DraftPlay cannot resume a draft."""
    sets = [x.strip() for x in a.sets.split(",") if x.strip()]
    mark = sdir / "draft_done.json"
    if mark.exists():
        return [sdir / st / "dump" for st in sets]
    if sdir.exists():
        set_aside(sdir, a.work, f"{sdir.parent.name}_{sdir.name}_" + time.strftime("%Y%m%d_%H%M%S"))
    (sdir / "s").mkdir(parents=True)
    cmd = jvm.java_cmd("forge.azbridge.DraftPlay", [
        f"-Daz.repo={repo_path(ROOT)}", f"-Daz.pods={pods}", "-Daz.gpp=0",
        "-Daz.draftrollout=false", "-Daz.rolloutpods=0", f"-Daz.threads={a.rrthreads}",
        f"-Daz.sets={','.join(sets)}", f"-Daz.blocks={','.join(BLOCK_OF.get(s, a.block) for s in sets)}",
        f"-Daz.seed={seed}", f"-Daz.drafttemp={a.draft_temp}",
        f"-Daz.xexpand={a.x_expand}", *frozen_bundle_flags(a, sdir / "stack"),
        f"-Daz.dumpdir={repo_path(sdir / 's' / 'dump')}"], xmx=a.xmx, home=FORGE)
    t0 = time.time()
    rc = run_draft_only(cmd, sdir / "s", f"frozen draft {sdir.name}")
    decks = sorted((sdir / "s" / "dump").glob("pod*_seat*.deck.txt"))
    if rc != 0 or len(decks) != pods * 8:
        raise SystemExit(f"frozen draft {sdir}: DraftPlay failed (exit {rc}, {len(decks)} of {pods * 8} decks); "
                         f"see {sdir / 's' / 'draftplay.log'}")
    for st in sets:
        (sdir / st / "dump").mkdir(parents=True, exist_ok=True)
    for d in decks:
        pod = int(re.match(r"pod(\d+)_seat\d+\.deck\.txt", d.name).group(1))
        shutil.move(str(d), str(sdir / sets[pod % len(sets)] / "dump" / d.name))
    info = {"pods": pods, "decks": len(decks), "seed": seed, "bundle": str(a.frozen_draft),
            "seconds": round(time.time() - t0, 1)}
    mark.write_text(json.dumps(info))
    return [sdir / st / "dump" for st in sets]


def fresh_eval(a, g: int) -> dict:
    """After generation g: the newest pilot and --eval-ref, each against Forge (tools/eval_vs_forge.py, paired and
    mirrored) on the SAME deals of pods drafted fresh for this eval, never trained on; scored per deal by
    mtg_az.pair_score, the difference with its se, per set. *** BOTH ARMS ON EVERY EVAL. *** The eval's decks are new
    each time, so the reference has no score on them until it plays them: the pairing is what makes generations
    comparable when their decks are not. An arm whose driver log already holds its result is not replayed."""
    import numpy as np
    from mtg_az.pair_score import deal_scores
    from tools.eval_paired_diff import deal_sets
    edir = a.work / "eval" / f"g{g:03d}"
    seed = frozen_seed(a, g, 1)
    dumps = frozen_draft(a, edir, a.fresh_eval_pods, seed)
    name = f"{a.work.name}_eval_g{g:03d}"
    run([PY, "tools/limited_decklist.py", *dumps, "--name", name, "--seats", "all", "--seed", str(seed),
         "--card-index", index_path(a)], log=edir / "decklist.log")
    decks = (ROOT / "data" / "az" / "limited" / name / "decklist.txt").resolve()
    b = a.frozen_draft
    flags = (f"-Daz.xexpand={a.x_expand} -Daz.matrix={repo_path(b / 'card_matrix.bin')} "
             f"-Daz.cardindex={repo_path(b / 'card_index.txt')} -Daz.oppprior={repo_path(b / 'opp_prior.tsv')}")
    arms = {"new": pilot_bin_for(a, g + 1), "ref": Path(a.eval_ref).resolve()}
    tags = {}
    for arm, w in arms.items():
        tag = f"{a.work.name}_e{g:03d}_{arm}"
        tags[arm] = tag + "_eval1"
        drv = ROOT / "logs" / f"{tag}.driver.log"
        if drv.exists() and '"paired_score"' in drv.read_text(errors="replace"):
            continue
        # --pilot-play-flags define how THIS run's pilot plays, so the new arm plays with them; the reference is the
        # pilot as it is served (--eval-ref), with none of them
        arm_flags = flags + (f" {a.pilot_play_flags}" if arm == "new" and a.pilot_play_flags else "")
        run([PY, "tools/eval_vs_forge.py", "--weights", w, "--name", tag, "--gen", "1", "--seed", "1",
             "--pairs", str(a.fresh_eval_pairs), "--threads", str(a.rrthreads), "--xmx", a.xmx, "--decks", decks,
             "--pilot-config", ROOT / "checkpoints" / a.pilot_run / "pilot_config.json",
             "--solver-value", solver_value_for(a), "--mull-head", a.mull_head or "none", f"--jvm-flags={arm_flags}"],
            log=drv, check=False)
    logs = ROOT / "logs"
    base, s = deal_scores(logs, tags["ref"]), deal_scores(logs, tags["new"])
    common = sorted(set(base) & set(s))
    out = {"decks": str(decks), "weights": {k: str(v) for k, v in arms.items()}, "pairs": len(common)}
    if len(common) < 2:
        out["error"] = f"too few paired deals ({len(common)}): see logs/{tags['new']}* and logs/{tags['ref']}*"
        return out
    d = np.array([s[k] - base[k] for k in common], dtype=float)
    out.update(new=round(float(np.mean([s[k] for k in common])), 4), ref=round(float(np.mean([base[k] for k in common])), 4),
               diff=round(float(d.mean()), 4), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 4))
    sets = deal_sets(logs, tags["ref"])
    out["per_set"] = {}
    for st in sorted(set(sets.values())):
        ks = [k for k in common if sets.get(k) == st]
        if len(ks) >= 2:
            ds = np.array([s[k] - base[k] for k in ks], dtype=float)
            out["per_set"][st] = {"pairs": len(ks), "diff": round(float(ds.mean()), 4),
                                  "se": round(float(ds.std(ddof=1) / np.sqrt(len(ds))), 4)}
    return out


def fresh_eval_trend(j: Path) -> list[tuple[int, float]]:
    """(generation, paired difference vs --eval-ref) of every fresh eval journalled so far, in generation order."""
    rows = {}
    for line in (j.read_text(encoding="utf-8").splitlines() if j.exists() else []):
        try:
            r = json.loads(line).get("p4_readout") or {}
        except ValueError:
            continue
        fe = r.get("fresh_eval") or {}
        if "diff" in fe:
            rows[r["gen"]] = fe["diff"]
    return sorted(rows.items())


def journal_fresh_eval(a, j: Path, g: int) -> None:
    """Run generation g's fresh eval, journal it as a readout (never counted as a generation) and print it with the
    phase's best so far and how many evals in a row now sit below that best: the two-down rule reads that count."""
    t = time.time()
    fe = fresh_eval(a, g)
    fe["seconds"] = round(time.time() - t, 1)
    with j.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"p4_readout": {"gen": g, "fresh_eval": fe}}) + "\n")
    trend = fresh_eval_trend(j)
    if "diff" not in fe or not trend:
        print(f"gen {g}: FRESH EVAL {fe}", flush=True)
        return
    best_g, best = max(trend, key=lambda x: x[1])
    below = 0
    for gg, v in reversed(trend):
        if gg <= best_g or v >= best:
            break
        below += 1
    print(f"gen {g}: FRESH EVAL new {fe['new']:+.4f} ref {fe['ref']:+.4f} diff {fe['diff']:+.4f} (se {fe['se']:.4f}, "
          f"{fe['pairs']} pairs) | best {best:+.4f} at gen {best_g}, {below} below it in a row | per set "
          + "  ".join(f"{st} {v['diff']:+.3f}+-{v['se']:.3f}" for st, v in fe.get("per_set", {}).items()), flush=True)


def frozen_loop(a) -> None:
    """--frozen-draft: each generation drafts --pods pods with the bundle (frozen), plays the pilot's one rnad_loop
    generation on their within-pod decklist (pilot_step: rollouts, or PPO with --pilot-ppo-clip), and every
    --eval-every generations scores it on freshly drafted pods against --eval-ref. Nothing of the draft stack trains,
    and the opponent prior, solver and mulligan head stay the bundle's.

    Resume: a journalled generation is done; a drafted one keeps its decks; a pilot generation already on disk is not
    trained again (the kill fell between its export and the journal); an eval that did not finish runs first."""
    j = a.work / "journal.jsonl"
    start = journal_gens(j)
    evalled = {gg for gg, _ in fresh_eval_trend(j)}
    print(f"frozen draft {a.frozen_draft}: generations {start}..{a.generations - 1}, {a.pods} pods each, pilot run "
          f"{a.pilot_run}, {'PPO clip %s' % a.pilot_ppo_clip if a.pilot_ppo_clip > 0 else 'rollouts'}, fresh eval "
          f"{a.fresh_eval_pods} pods x {a.fresh_eval_pairs} pairs vs {a.eval_ref} every {a.eval_every}", flush=True)
    due = lambda gg: a.fresh_eval_pods > 0 and a.eval_every > 0 and (gg + 1) % a.eval_every == 0   # noqa: E731
    if start > 0 and due(start - 1) and (start - 1) not in evalled:
        journal_fresh_eval(a, j, start - 1)
    ck = ROOT / "checkpoints" / a.pilot_run
    for g in range(start, a.generations):
        t0 = time.time()
        gdir = a.work / f"g{g:03d}"
        dumps = frozen_draft(a, gdir, a.pods, frozen_seed(a, g, 0))
        rec = {"gen": g, "frozen_draft": str(a.frozen_draft), "draft": json.loads((gdir / "draft_done.json").read_text())}
        print(f"gen {g}: drafted {rec['draft']}", flush=True)
        if (ck / f"gen{g:03d}.bin").exists():
            rec["play"] = {"resumed": f"{ck / f'gen{g:03d}.bin'} exists; not trained again"}
        else:
            rec["play"] = pilot_step(a, g, gdir, dumps=dumps)
        rec["seconds"] = round(time.time() - t0, 1)
        with j.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"p4": rec}) + "\n")
        print(f"gen {g}: done in {rec['seconds']:.0f} s", flush=True)
        if due(g):
            journal_fresh_eval(a, j, g)
        for old in sorted(a.work.glob("g[0-9][0-9][0-9]"))[:-a.keep_gens]:
            shutil.rmtree(old, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    """The loop's arguments: main parses the command line with it, launch_namespace a run's recorded launch line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--init", action="store_true", help="build --work from the warm start first")
    ap.add_argument("--init-nets", type=Path, default=None,
                    help="build --work from a prepared dir of drafter.pt + builder_{land,spell}.pt "
                         "(tools/builder_land_head.py) instead of the 17lands warm start")
    ap.add_argument("--universe-dir", type=Path, default=None,
                    help="the run's OWN card matrix, index, draft universe and opponent prior (card_matrix.bin, "
                         "card_index.txt, draft_universe.bin, opp_prior.tsv): every child and JVM reads and the "
                         "residual refresh writes these, never the shared limited files, which are digest-checked "
                         "every generation")
    ap.add_argument("--opp-seed-pods", type=int, default=16,
                    help="with --universe-dir and no history: pods drafted and built (no games) for generation 0's "
                         "opponent prior")
    ap.add_argument("--cube", default=None,
                    help="draft a Forge CUBE (res/draft/<NAME>.draft over res/cube/<NAME>.dck) as the one set of "
                         "--sets; needs --universe-dir")
    ap.add_argument("--force-init", action="store_true")
    ap.add_argument("--warm", type=Path, default=ROOT / "data/az/m10w", help="dir with the imitation drafter.pt + builder.pt")
    ap.add_argument("--pools-corpus", type=Path, nargs="+", default=[ROOT / "data/az/mana_seats"],
                    help="M10 build corpora whose pools the init's fold/distil fit on")
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--pods", type=int, default=120,
                    help="pods per generation, all drafted and built at --draft-temp: every one feeds the OUTCOME "
                         "gradient; the first --rollout-pods also get draft/build deviations. "
                         "*** RAISED FOR M10-M15, PAID FOR BY --kinds splash. *** "
                         "Splitting the old count over six sets would starve each set of per-card sightings: "
                         "single-gen SE would rise above the across-card signal spread and per-card "
                         "reliability would fall. Dropping the per-card deviation kinds cuts the step's "
                         "games so much that the larger pod count costs the SAME wall time as "
                         "the old count and restores most of the reliability; more pods buy a little more for more time")
    ap.add_argument("--rollout-pods", type=int, default=16, help="pods that get deviations (DraftRollout -Daz.rolloutpods)")
    ap.add_argument("--gpp", type=int, default=4,
                    help="games per pairing: 4 = 28 paired replays per deviation (the user: more replays per change) "
                         "and sharper base-game win shares for the outcome gradient")
    ap.add_argument("--draft-temp", type=float, default=1.0,
                    help="draft AND spell/mana build temperature. T=1 with common random numbers (NetDrafter's aligned "
                         "stream, NetBuilder's per-seat streams): a pod replays exactly, and the outcome gradient has "
                         "the behaviour distribution it needs")
    ap.add_argument("--rollout-board", action=argparse.BooleanOptionalAction, default=True,
                    help="play the rest of each rollout pod's best-of-3 match after its base game, sideboarding with "
                         "the spell net's head, and record sideboard deviations and postboard draws")
    ap.add_argument("--board-train", action=argparse.BooleanOptionalAction, default=True,
                    help="update the spell net's sideboard head from each generation's sideboard deviations "
                         "(tools/train_sideboard_from_devs.py)")
    ap.add_argument("--fixed-lands", type=int, default=17,
                    help="EVERY agent deck plays exactly this many lands, in the draft step AND the full-stack evals "
                         "(-Daz.buildfixedlands); the user: force 17 rather than risk 13- or 20-landers. 0 = the land net")
    ap.add_argument("--outcome-grad", action=argparse.BooleanOptionalAction, default=True,
                    help="also train the drafter and the spell/mana nets with m10f2's outcome R-NaD step on every pod "
                         "(dense: ~16k pick rows/gen) alongside the rollouts (sparse, counterfactual)")
    ap.add_argument("--og-eta", type=float, default=0.05, help="outcome step: R-NaD eta (m10f2's)")
    ap.add_argument("--value-ramp-gens", type=int, default=10,
                    help="generations over which --wwd-weight and --dwwd-weight ramp linearly from 0 "
                         "to full. Win-when-drawn is NOISE early: a card gets few "
                         "sightings in generation 1, so its error bar is bigger than the across-card "
                         "signal spread -- and only the decay's "
                         "window of many generations gets SE well under it. Full strength from generation 1 "
                         "would train the nets toward sampling noise, and that damage sits in the "
                         "weights afterwards. 0 disables the ramp")
    ap.add_argument("--og-epochs", type=int, default=8,
                    help="outcome step: optimizer steps per generation for the drafter AND builder "
                         "(full_batch is on, so epochs == steps). A single step, against the "
                         "pilot's thousand-odd, is far too few: offline on one generation's corpus, "
                         "more steps move the card ordering further than several generations of the "
                         "1-step recipe, for a small entropy drop and p_top rise. 8 is the conservative first move; raise it "
                         "once per-epoch is_ratio shows the off-policy cost, which is the one "
                         "hazard still unmeasured. Do NOT raise this and --og-lr together")
    ap.add_argument("--og-lr", type=float, default=3e-4, help="outcome step: drafter lr (m10f2's)")
    ap.add_argument("--og-build-lr", type=float, default=1e-4,
                    help="outcome step: builder lr. Keep it near --og-lr for the drafter: "
                         "1e-5 is a large throttle on the ONLY "
                         "channel that carries per-card value to the builder. "
                         "the outcome step is where wwd, the residual and the play rates enter "
                         "(millions of drawn-game sightings behind them); the rollout step, which "
                         "trains the builder at the full 1e-4, carries DEVIATIONS ONLY, and those "
                         "are few per generation across all six sets. Throttling the far richer "
                         "channel shows up as the two nets disagreeing sharply on the same card: "
                         "the builder plays a strongly negative-residual card and benches a "
                         "strongly positive, well-measured one -- and NOT as a curve artefact. Watch "
                         "colours_mean and top2_colour_share in the journal: "
                         "builder over-training shows up there as colour creep before anywhere else.")
    ap.add_argument("--og-build-roles", default="",
                    help="outcome step: builder roles trained. Default none: the builder nets are untrained BY DESIGN "
                         "(the user's); decks are made by the shape pass, the mana solve and the joint search, so a "
                         "builder-training run must name its roles on purpose")
    ap.add_argument("--og-rank-weight", type=float, default=0.0,
                    help="outcome step: the spell builder's ranking term (train_draft_rnad --rank-weight; "
                         "factored_build.rank_pairs_loss): push a benched, castable, well-measured card above the "
                         "card picked when the value table rates it better by --og-rank-margin. 0 = off")
    ap.add_argument("--pool-baseline", type=int, default=0,
                    help="1: the builder's reward is baselined by the pool's predicted strength (tools/pool_strength fit "
                         "on the value collections and this run's past generations, train_draft_rnad --pool-baseline). "
                         "0 (default): off. Each generation's score file is written either way")
    ap.add_argument("--pool-judge-scores", type=Path, default=ROOT / "data/az/pool_scores_judge",
                    help="the value collections' score files (tools/pool_strength export-judge)")
    ap.add_argument("--pool-loop-weight", type=float, default=2.0, help="pool_strength fit --loop-weight")
    ap.add_argument("--pool-halflife", type=float, default=10.0, help="pool_strength fit --halflife")
    ap.add_argument("--pool-seeds", type=int, default=3, help="pool_strength fit --seeds")
    ap.add_argument("--build-swap-min-neff", type=float, default=1000.0,
                    help="the shape pass's value table (card_value_filter.write_build_values): a card is measured with "
                         "n_eff and the value filter's draws both at least this")
    ap.add_argument("--og-rank-margin", type=float, default=0.01, help="train_draft_rnad --rank-margin")
    ap.add_argument("--og-rank-min-neff", type=float, default=1000.0, help="train_draft_rnad --rank-min-neff")
    ap.add_argument("--set", default="M10", help="single-set runs; ignored when --sets is given")
    ap.add_argument("--block", default="Magic 2010")
    ap.add_argument("--multiset", type=int, default=1,
                    help="1 (default): draft ALL sets in ONE JVM via -Daz.sets, so every pod is built "
                         "before any game and all six sets' games share DraftPlay's one queue -- the "
                         "straggler tail is paid once a generation, not once a set, and every decklist "
                         "is on disk early. 0: the old one-JVM-per-set path, which plays each set to "
                         "completion before the next one drafts.")
    ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15",
                    help="*** EVERY SET IS DRAFTED EVERY GENERATION. *** --pods and --rollout-pods are split "
                         "across them, and each set gets its own g<NNN>/<SET>/ with its own corpora, "
                         "deviations and dump. The OUTCOME step takes all of them as several --draft-corpus "
                         "arguments and accumulates each one's full-batch gradient weighted by its rows "
                         "before stepping ONCE, so every update is a compromise across formats and never "
                         "chases whatever was drafted last. The corpora are "
                         "NEVER merged: cand_card indexes into that SET's universe (M10 has 229 cards, M15 "
                         "has 249), so the same integer means different cards. Empty = single-set --set")
    ap.add_argument("--kinds", default="splash,spell,pickwwd,twocolour",
                    help="deviation kinds. No land: the user baked 17 into the land prior (frozen) rather than vary it. "
                         "No pick or mana: per-card quality is carried by win-when-drawn, which has far more samples "
                         "per card than a deviation can buy. SPLASH is not per-card: it cuts every off-colour spell "
                         "and rebuilds the mana base, pooled over all splash deviations. SPELL is TARGETED when "
                         "wwd.tsv exists (DraftRollout.DEV_WWD): the deck's lowest-wwd played spell against its "
                         "best on-colour benched one, only when that gap is at least -Daz.devwwdmin -- the builder's "
                         "own wwd term is small beside its learned preferences, so a replayed swap is the direct "
                         "counterfactual for keeping a weak card over better on-colour ones. PICKWWD retakes a pick with the "
                         "seat's second colour's better-wwd card (the drafter consolidating); TWOCOLOUR rebuilds a mono "
                         "deck with its pool's second colour (the builder consolidating): no other kind replays either")
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--rrthreads", type=int, default=12, help="threads of the full-stack eval's JVM (not the draft step)")
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--shards", type=int, default=1,
                    help="DraftPlay JVMs for the draft/build rollout step, each on its own pods (see draftplay)")
    ap.add_argument("--shard-threads", type=int, default=12, help="game threads per draft-step JVM")
    ap.add_argument("--rollout-picks", type=int, default=1,
                    help="deck-changing PICK deviations per seat per generation (DraftRollout -Daz.rolloutpicks): the "
                         "drafter's signal lever -- each costs one more set of that seat's replays")
    # ---- where the drafter's two FREE signals go (see card_play_rates.py) ----
    ap.add_argument("--wwd-weight", type=float, default=0.5,
                    help="weight on WIN-WHEN-DRAWN in the builder's loss: play more of what wins "
                         "when it reaches hand. Deliberately smaller than --play-weight because the "
                         "statistic is CORRELATIONAL -- it is scored against each deck's own "
                         "baseline and scaled by the slope fitted against the (unbiased) deviation "
                         "estimates, but selection into decks is not controlled. It must not "
                         "override curve or colour: WATCH colours_mean, and if it climbs toward 3 "
                         "the five-colour pile is coming back and this is the first suspect. "
                         "IN SD OF CARD SIGNAL, not raw advantage units -- in the latter it is "
                         "negligible against the policy loss. "
                         "*** DO NOT RAISE IT (e.g. to 3.0) UNTIL THIS TERM IS CONDITIONAL. *** Unlike the drafter's --dwwd-weight, this "
                         "term is a PLAIN per-card table with no colour conditioning -- the drafter "
                         "multiplies by lift(colour fit, pick phase) and the builder multiplies by "
                         "nothing. So 'match the builder to the drafter' was wrong: at 3.0 it pulls "
                         "toward high-win-when-drawn cards REGARDLESS of whether the deck can cast "
                         "them: 4+-colour decks multiply, top-2 colour share falls and the gate "
                         "arm 1v7 drops. That is the five-colour pile. Fix first -- condition the "
                         "value on the DECK's own colour composition, reusing cond_value's shape -- "
                         "then re-size by measurement")
    # *** 0.5, NOT THE OLD 3.0: THE COMPENSATION 3.0 EXISTED FOR HAS EXPIRED. ***
    # 3.0 kept the mostly-COLOUR play term from drowning out card quality at a time when the wwd
    # residual in the card matrix contributed essentially nothing. Normalising that column made it
    # a real input, so card quality now reaches the drafter through TWO channels while the colour
    # signal (--play-weight) has not moved -- and self-play erodes the drafter's colour discipline.
    # Re-size by MEASUREMENT, not by restoring 3.0: watch tools/pool_concentration.py against the
    # human reference.
    ap.add_argument("--dwwd-weight", type=float, default=0.5,
                    help="weight on the DRAFTER's card-value term, P(builder plays it) x wwd, in sd "
                         "of card signal. The pick policy's only DIRECT line to 'does this card "
                         "win': before it, value arrived as play rate (which says the builder runs "
                         "the card, not that it wins) and through the deviation posterior. The "
                         "product is the point -- a card that wins when drawn but never makes the "
                         "deck is worth nothing to draft. Watch colours_mean, piles and wide. "
                         "SIZED AGAINST THE PLAY TERM: the term contributes weight x E_pi[value], and "
                         "if that is small against the play term, the mostly-COLOUR signal drowns "
                         "the one about card quality. Read `dwwd_start` in outcome.jsonl and set this "
                         "to (the play term's contribution) / dwwd_start for parity with it; "
                         "--dwwd-lift-pow shrinks E_pi[value] by shrinking the lifts")
    # The drafter's two COLOUR DISCOUNTS. Both read the colour-fit lift grid (play_lift.tsv): the value term
    # sharpens it (lift ** --dwwd-lift-pow), the conditional play cost reads it as a probability (lift **
    # --play-lift-pow). Together they make an off-colour card in pack 2 worth almost nothing and expensive to
    # take: a rule about speculation, not a measurement of it. 0 on both removes the colour half and leaves
    # the outcome step and pick deviations to decide whether speculating wins. The builder's own lift is
    # separate (train_draft_rnad --build-lift-pow) and is not touched here.
    ap.add_argument("--play-est", action="store_true",
                    help="replace the drafter's colour-fit grid (on-colour play rate x lift, in the value term and the "
                         "conditional play cost) with a learned P(a card taken here makes this seat's deck), refit "
                         "every generation (tools/play_estimate.py); the lift-pow knobs then apply only to the grid's "
                         "share")
    ap.add_argument("--play-est-alpha", type=float, default=1.0, help="share of the learned estimate (1 = it alone)")
    ap.add_argument("--play-est-gens", type=int, default=3,
                    help="generations of picks each refit reads, this one included (those still on disk)")
    ap.add_argument("--play-est-steps", type=int, default=4000)
    ap.add_argument("--play-est-all", action="store_true",
                    help="refit the play estimate FROM SCRATCH every generation on every generation's picks: each "
                         "generation's draft and build corpora are copied into <work>/play_est_corpora first, because "
                         "the loop deletes its generation dirs. Without it: warm start on the last --play-est-gens")
    ap.add_argument("--dwwd-lift-pow", type=float, default=2.0,
                    help="exponent on the colour-fit lift in the drafter's value term; 0 = no off-colour discount")
    ap.add_argument("--build-discount", default="splash",
                    help="train_draft_rnad --build-discount: which cards the builder's colour discount reaches")
    ap.add_argument("--draft-discount", default="grid",
                    help="train_draft_rnad --draft-discount: which cards the drafter's colour discount reaches")
    ap.add_argument("--play-lift-pow", type=float, default=1.0,
                    help="exponent on the colour-fit lift in the conditional play cost; 0 = the cost reads "
                         "playability alone, not the pool's colours")
    ap.add_argument("--play-weight", type=float, default=1.0,
                    help="weight on the BUILDER's verdict in the drafter's outcome step: the policy "
                         "pays E_pi[-log p_play(card)], so mass on cards the builder benches costs. "
                         "0 = the old behaviour, where a benched pick was invisible to the gradient "
                         "(a benched card never enters a game, so it cannot move a win share). "
                         "Calibrated on one generation: a much larger dose moved "
                         "the measure only modestly and grad_norm a little, so 1.0 is visible in a few "
                         "generations and nowhere near a shock")
    ap.add_argument("--terminal-rows", action="store_true", default=True,
                    help="record the FINISHED board of every pilot game (one row per seat) into "
                         "<work>/terminal/gNNN -- the states NO value head has ever seen, since a "
                         "player at <=0 life ends the game before a decision can be recorded there. "
                         "Needed StateEncoder to resolve seats against getRegisteredPlayers(): "
                         "getPlayers() drops the loser at game over, so the first version wrote "
                         "'opponent at 20 life, we won' on every row. Now verified: win rows "
                         "have the opponent dead and loss rows have us dead. --no-terminal-rows "
                         "to skip")
    ap.add_argument("--no-terminal-rows", dest="terminal_rows", action="store_false")
    ap.add_argument("--x-expand", default="1", choices=["0", "shadow", "1"],
                    help="who picks X on an X-cost spell: '1' our 1-ply expansion (clone, resolve "
                         "the spell, value the board with our head), 'shadow' compute ours but play "
                         "Forge's affordable maximum, '0' Forge's maximum only. Note the X=0 BUG FIX "
                         "is unconditional and applies at all three settings -- without it X "
                         "resolves as 0 and every X spell is a blank")
    ap.add_argument("--shard-xmx", default="4g", help="heap per draft-step JVM when --shards > 1 (else --xmx)")
    ap.add_argument("--game-timeout", type=int, default=180000)
    ap.add_argument("--pilot-run", default=None, help="rnad_loop run name for the pilot's play rollouts")
    ap.add_argument("--frozen-pilot", type=Path, default=None,
                    help="DRAFT AND BUILD ONLY: this exported pilot (.bin) plays every game and is never trained, "
                         "re-exported or given a refreshed mulligan head; the gameplay step does not run")
    ap.add_argument("--frozen-pilot-matrix", type=Path, default=None,
                    help="with --frozen-pilot (required): the card matrix that pilot was trained on. The loop rewrites "
                         "its own matrix every generation, and a frozen pilot reading it would be served inputs it "
                         "never fitted. A path without spaces (the space-free junction): the eval passes it through "
                         "a whitespace-split flag string")
    ap.add_argument("--pilot-init", type=Path, default=pilot_registry.SERVED["limited"],
                    help="the net the pilot run starts from (default: the served limited pilot)")
    ap.add_argument("--pilot-games", type=int, default=7200, help="play-rollout games per generation (deals x 6)")
    ap.add_argument("--solver-value", type=Path, default=ROOT / "checkpoints/value/solverfit_judge_p6e006_trunk2.bin",
                    help="value net the pilot's combat solver ranks with (see rnad_loop --solver-value). The default is "
                         "the judge refit with its trunk free on a value collection, read through its OWN matrix (the "
                         "<bin>.matrix sidecar): it is fixed by design while the loop's matrix moves, and refreshed only "
                         "by a deliberate refit. No .pt sits beside it, so the per-generation re-export cannot re-stamp "
                         "it with the new matrix.")
    ap.add_argument("--mull-head", type=Path, default=ROOT / "data/az/mulligan_v2_m10.mull.txt")
    ap.add_argument("--label-net", type=Path, default=None,
                    help="rnad_loop --label-net, only to restate the grader: the pilot's rollout labels are graded by "
                         "the judge (--solver-value's checkpoint), and rnad_loop refuses any other net")
    ap.add_argument("--anchor-every", type=int, default=5)
    ap.add_argument("--draft-epochs", type=int, default=2)
    ap.add_argument("--draft-lr", type=float, default=1e-4)
    ap.add_argument("--build-bundle", type=Path, default=None,
                    help="the served agent bundle whose build settings every deck the run builds uses (draft step, "
                         "evals, opponent seed: its azagent.properties' az.build* lines and the limited mana solver; "
                         "build_decode_flags), with this run's own value table and nets. Required unless --frozen-draft")
    ap.add_argument("--roll-deck-lr", type=float, default=None,
                    help="--build-credit deck: the rollout step's lr for the deck term (train_draft_rollout --deck-lr; "
                         "default its --lr)")
    ap.add_argument("--build-critic", default=None,
                    help="train_draft_rnad --build-critic: per-pick spell advantages from a tools/deck_critic critic")
    ap.add_argument("--build-critic-lambda", type=float, default=0.9, help="train_draft_rnad --build-critic-lambda")
    ap.add_argument("--build-critic-credit", choices=("split", "gae"), default="split",
                    help="train_draft_rnad --build-critic-credit")
    ap.add_argument("--build-critic-centre", action=argparse.BooleanOptionalAction, default=True,
                    help="train_draft_rnad --build-critic-centre")
    ap.add_argument("--build-ppo-eps", type=float, default=None,
                    help="train_draft_rnad --build-ppo-eps: the builder's PPO clip apart from the drafter's")
    ap.add_argument("--ppo-dual-clip", type=float, default=3.0,
                    help="train_draft_rnad --ppo-dual-clip: the drafter's dual clip; 0 = off")
    ap.add_argument("--ppo-eps", type=float, default=0.2,
                    help="train_draft_rnad --ppo-eps: the outcome step's PPO clip (the drafter's and the builder's)")
    ap.add_argument("--build-minibatch", type=int, default=0,
                    help="train_draft_rnad --build-minibatch: the builder steps every ~N decks (0 = once per epoch)")
    ap.add_argument("--build-ppo-clip", choices=("deck", "step"), default="deck",
                    help="train_draft_rnad --build-ppo-clip: the builder's PPO ratio per deck or per pick")
    ap.add_argument("--card-term-share", type=float, default=0.25,
                    help="draft and deck credit: each per-card term's spread as a share of the game result's "
                         "(train_draft_rnad --card-term-share)")
    ap.add_argument("--draft-credit", choices=("pick", "draft"), default="pick",
                    help="the drafter's outcome credit (train_draft_rnad --draft-credit): per pick, or the draft as one "
                         "action")
    ap.add_argument("--value-head-weight", type=float, default=0.0,
                    help="train the value heads on the result, detached from the trunk, while nothing reads them "
                         "(train_draft_rnad --value-head-weight)")
    ap.add_argument("--build-credit", choices=("pair", "deck"), default="pair",
                    help="the builder's credit in BOTH training steps: 'deck' = the deck as one unit (the outcome "
                         "step's spell and mana gradient, train_draft_rnad --build-credit; the rollout step's spell "
                         "deviations, train_draft_rollout --build-credit); 'pair' = per pick / per card pair")
    ap.add_argument("--value-filter", type=int, default=1,
                    help="1: per-card wwd and residual come from tools/card_value_filter (a per-card filter, published "
                         "at a bounded rate, refreshed BEFORE training); needs value_filter.json in --work "
                         "(card_value_filter init). 0: the old per-generation rebuild after training")
    ap.add_argument("--value-refit-at", type=int, default=None,
                    help="the generation whose value-filter step refits the feature prediction (card_value_filter "
                         "--refit). A run started with an EMPTY filter has no prediction, so its residual column stays 0 "
                         "until one is fitted; zero every consumer's weight on the column first "
                         "(tools/zero_residual_weight), so the nets learn to read it from nothing")
    ap.add_argument("--value-budget-pp", type=float, default=1.2,
                    help="the most the residual refresh may move the drafter's per-card pick probabilities "
                         "(sd, percentage points) in one generation")
    ap.add_argument("--residual-every", type=int, default=1,
                    help="recompute the per-card residual and rebuild the card representation "
                         "around it every N generations (0 = never, and the column then freezes "
                         "at whatever wwd said when it was last built). DEFAULT 1: wwd moves every "
                         "generation and the residual is the only place per-card value can live, "
                         "so a stale column is a stale opinion. Costs one matrix + index + "
                         "universe rebuild and two weight re-exports; no checkpoint is remapped, "
                         "because only the VALUES change and every width is unchanged.")
    ap.add_argument("--eval-every", type=int, default=5, help="full-stack eval every N gens (0 = never)")
    ap.add_argument("--eval-pods", type=int, default=64)
    ap.add_argument("--mull-refresh-every", type=int, default=10,
                    help="every N gens, refresh the mulligan head on the pilot run's logged openers "
                         "(tools/refresh_mulligan_head.py) and use it from the next generation; 0 = never")
    ap.add_argument("--stop-after", choices=["draft", "pilot"], default=None,
                    help="stop the first generation after this step (no net of the draft/build loop is updated yet, so "
                         "a relaunch resumes it): for measuring a step on the real workload")
    ap.add_argument("--pilot-every", type=int, default=1,
                    help="run the pilot's gameplay-rollout step only every N generations (if the pilot is close to "
                         "Forge, freeze it and spend the time on pods, with periodic pilot updates); between, the draft "
                         "step uses the newest pilot checkpoint")
    ap.add_argument("--decomp-every", type=int, default=0,
                    help="every N gens, split progress into (A) GAMEPLAY only -- the pilot on the fixed Forge M10 "
                         "deals of Phase 1 -- and (B) DRAFT/BUILD only -- our drafter + "
                         "builder vs Forge's with FORGE piloting every seat. 0 = never. "
                         "*** DEFAULT 0: what matters is the win, not which half produced it. *** Neither arm feeds the gate, which is the FULL-STACK 1v7/7v1 from "
                         "--eval-every: our drafter + builder + pilot against Forge's. This is a DIAGNOSTIC -- turn it "
                         "back on (one flag) when the full-stack number moves and you need to know which half moved it. "
                         "(B)'s Forge-piloted lens is fair only while the pilot is near parity with Forge")
    ap.add_argument("--play-eval-decks", default="current",
                    help="(A)'s deals. 'current' (default) = THIS generation's own decks, which is what the pilot "
                         "trains on and plays -- eval always uses the latest decks; the "
                         "arms are paired on identical deals, so the pilot comparison is unaffected by deck quality "
                         "moving. A path pins a fixed list instead -- Phase 1's Forge-drafted M10 decklist was the "
                         "old default, and its numbers are on THOSE decks")
    ap.add_argument("--draft-chunks", type=int, default=1,
                    help="split the draft step into N SEQUENTIAL chunks of pods, each resumable. DEFAULT 1, and "
                         "resumability is NOT worth raising it: each chunk is its own JVM, so its work pool covers "
                         "only its own pods and you pay a straggler tail and a cold-JVM warmup PER CHUNK -- which is "
                         "what the 48-pod single pool was built to avoid. Per-pod checkpointing inside the one pool "
                         "is the resumable design; this flag stays for A/Bs")
    ap.add_argument("--pilot-jvm-flags", default="",
                    help="extra -D flags for the pilot's self-play JVM, e.g. '-Daz.drawsec=0'")
    ap.add_argument("--pilot-play-flags", default="",
                    help="-D flags that define HOW THE PILOT PLAYS (its layout and play rules, e.g. '-Daz.handzone=0 "
                         "-Daz.topzones=0'), passed to every JVM it plays in: the draft step, the full-stack eval and its "
                         "self-play. A flag only the rollouts read belongs in --pilot-jvm-flags. Paths without spaces")
    ap.add_argument("--pilot-roll-force", default=None,
                    help="the pilot's rnad_loop --roll-force, 'type:weight,...' (FORCED deviation types, deviated at "
                         "whatever the policy's probability); default: rnad_loop's own")
    ap.add_argument("--solver-refit", action=argparse.BooleanOptionalAction, default=False,
                    help="refit the combat solver's value net every generation (rnad_loop --solver-value-refit). "
                         "A COLD SWAP of the refit head onto a policy trained against the frozen one plays "
                         "much worse in paired deals, but the pilot never trained with it. Pass "
                         "--solver-refit to train with it for several generations, which is the real test")
    ap.add_argument("--solver-forge-glob", default="data/az/c_forgevf_m10_c*_b*",
                    help="Forge-vs-Forge corpora mixed into each refit (the solver BEATS Forge's "
                         "combat only when ranked by a Forge-regressed head; self-play alone made it worse)")
    ap.add_argument("--solver-forge-batches", type=int, default=1)
    ap.add_argument("--joint", action=argparse.BooleanOptionalAction, default=True,
                    help="the builder's joint spell-and-land search (NetBuilder.jointSearch): its tables refit every "
                         "generation from our newest games (joint_step) and carried in the run's stack; --no-joint: off")
    ap.add_argument("--pairs-every", type=int, default=0,
                    help="refit the pair table (tools/pair_values: the builder's pair term, the drafter's synergy input) "
                         "every N generations on --pairs-base plus every generation's kept games, and publish it into "
                         "the next generation's stack; 0 = off (pairs_step)")
    ap.add_argument("--partners", action=argparse.BooleanOptionalAction, default=False,
                    help="the builder's partner term (PartnerTerm: each card's partners in its deck, by its own effect): "
                         "refit with the pair table (partners_fit) and carried in the run's stack; needs --pairs-every")
    ap.add_argument("--partners-dump", type=Path, default=None,
                    help="the card dump tools/partner_classes reads (default: its own, data/card_dump.jsonl)")
    ap.add_argument("--pairs-base", nargs="*", default=[], help="globs of the base collection's drawn tables")
    ap.add_argument("--pairs-base-decks", nargs="*", default=[str(ROOT / "data" / "az" / "limited")],
                    help="roots holding the base collection's decks (<root>/<chunk>/decks)")
    ap.add_argument("--pairs-base-pools", nargs="*", default=[],
                    help="globs of the base collection's pool dumps: the rates of the first fit, before any generation "
                         "is kept")
    ap.add_argument("--pairs-rate-gens", type=int, default=3,
                    help="the rates (a typical deck of ours) come from this many newest kept generations")
    ap.add_argument("--pairs-turn", type=int, default=12, help="pairs drawn together by this game turn")
    ap.add_argument("--pairs-plant", type=float, default=3.0, help="the planted check's pp")
    ap.add_argument("--pairs-plant-every", type=int, default=10,
                    help="run the planted check on every Nth generation's pair fit (and the first fit); 0 = never")
    ap.add_argument("--pairs-edition", default="", help="Forge edition file for rarity (default --block)")
    ap.add_argument("--keep-gens", type=int, default=2,
                    help="per-generation dirs kept (corpora are large, and a multi-set generation writes one "
                         "per set). Only the CURRENT generation's corpora are trained on -- every set is "
                         "drafted every generation -- so this is for post-hoc diagnosis, not correctness. "
                         "(It briefly had to exceed the set count, under an earlier design where the outcome "
                         "step walked BACK for one corpus per set; that design is gone.)")
    ap.add_argument("--frozen-draft", type=Path, default=None,
                    help="an agent bundle (tools/agent_bundle.py) whose drafter and builders draft and build every "
                         "generation's pods, FROZEN, with its build settings: only the pilot trains, on new decks each "
                         "generation, and reads the bundle's own card matrix, index and opponent prior. No games in "
                         "the draft step, no draft or build training, no value filter, no prior refresh; the "
                         "readout is --fresh-eval-pods")
    ap.add_argument("--pilot-ppo-clip", type=float, default=0.0,
                    help="the pilot step trains by PPO (rnad_loop --ppo-clip EPS --rollouts 0 --eta 0) instead of "
                         "rollouts; 0 = rollouts")
    ap.add_argument("--pilot-ppo-critic-init", type=Path, default=None,
                    help="with --pilot-ppo-clip: the critic's starting checkpoint (rnad_loop --ppo-critic-init)")
    ap.add_argument("--pilot-epochs", type=int, default=None, help="the pilot step's rnad_loop --epochs")
    ap.add_argument("--pilot-lr", type=float, default=None, help="the pilot step's rnad_loop --lr")
    ap.add_argument("--fresh-eval-pods", type=int, default=0,
                    help="--frozen-draft: every --eval-every generations, draft this many pods fresh (never trained on) "
                         "and score the newest pilot and --eval-ref against Forge on the same deals of their decks")
    ap.add_argument("--fresh-eval-pairs", type=int, default=1080, help="deals per fresh eval arm (eval_vs_forge --pairs)")
    ap.add_argument("--eval-ref", type=Path, default=None,
                    help="the exported pilot (.bin) every fresh eval pairs the newest generation against")
    return ap


def launch_namespace(work: Path):
    """The run's arguments as its last launch parsed them (<work>/launch_args.txt), resolved as main resolves them: an
    offline step reads the run's own settings instead of retyped flags."""
    import shlex
    line = (Path(work) / "launch_args.txt").read_text(encoding="utf-8").strip().splitlines()[-1].split("\t", 1)[-1]
    argv = shlex.split(line, posix=False)
    k = next(i for i, x in enumerate(argv) if x.replace("\\", "/").endswith("tools/phase4_loop.py"))
    return resolve_args(build_parser().parse_args([x.strip('"') for x in argv[k + 1:]]))


def main() -> None:
    a = resolve_args(build_parser().parse_args())
    # *** WRITE DOWN HOW THIS RUN WAS STARTED. ***
    # A long run gets killed and relaunched many times, and without this the exact command exists
    # ONLY in the operator's head. Relaunching from a launcher script that looks authoritative but
    # never started the process can drop flags silently: --mull-head DEFAULTS to the M10-only
    # mulligan_v2_m10.mull.txt, so omitting it does not disable the head -- it swaps in the wrong one
    # for a six-set run -- and the only recovery is reading az.* flags back out of a collected
    # corpus's run_conditions.
    # One append-only line per launch, so the history of how a run has been driven is on disk.
    try:
        a.work.mkdir(parents=True, exist_ok=True)
        with (a.work / "launch_args.txt").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{sys.executable} "
                    + " ".join(sys.argv) + "\n")
    except OSError as e:                      # bookkeeping must never stop a run
        print(f"could not record launch args ({e})", flush=True)
    if a.frozen_draft:
        frozen_loop(a)
        return
    # The newest REFRESHED mulligan head for this pilot run, if any (tools/refresh_mulligan_head.py, below).
    refreshed = sorted((ROOT / "data" / "az").glob(f"mulligan_{a.pilot_run}_g[0-9][0-9][0-9].mull.txt"))
    if a.mull_head and refreshed:
        a.mull_head = refreshed[-1]
        print(f"mulligan head: the newest refresh {a.mull_head.name}", flush=True)
    if a.init:
        init_work(a)
    elif a.init_nets:
        init_from_nets(a)
    check_shared(a, "launch")
    if _uni(a) and journal_gens(a.work / "journal.jsonl") == 0:
        a.set = [x.strip() for x in a.sets.split(",") if x.strip()][0]
        print(f"opponent seed: {seed_opp_decks(a)}", flush=True)
    j = a.work / "journal.jsonl"
    start = journal_gens(j)
    # *** AN EMPTY VALUE FILTER NEVER FILLS THE RESIDUAL COLUMN ON ITS OWN. *** A filter started with init --fresh has no
    # feature prediction, the residual is measured against one, and update fits it only with --refit: without a planned
    # first fit the column reads 0 for every card for the whole run and nothing says so.
    if a.value_filter and (a.work / "value_filter.json").exists():
        _vf = json.loads((a.work / "value_filter.json").read_text(encoding="utf-8"))
        if not _vf.get("pred") and (a.value_refit_at is None or a.value_refit_at < start):
            raise SystemExit(f"{a.work / 'value_filter.json'} has no feature prediction, so the residual column stays 0 "
                             f"for every card, and no first fit is planned at or after generation {start}. Zero every "
                             f"consumer's weight on the column (tools/zero_residual_weight.py) and pass "
                             f"--value-refit-at G (G >= {start}).")
    print(f"phase 4: generations {start}..{a.generations - 1}, {a.pods} pods, kinds {a.kinds}", flush=True)
    set_list = [x.strip() for x in a.sets.split(",") if x.strip()] or [a.set]
    if a.partners and a.pairs_every <= 0:
        raise SystemExit("--partners is refit with the pair table: it needs --pairs-every")
    if a.pairs_every > 0:
        if len(set_list) > 1:
            raise SystemExit("--pairs-every: the pair table is one set's; a multi-set run has no single table")
        if pairs_table(a) is None:
            # the first table, before any generation drafts with it: the base collection (and any generation a killed
            # run already kept), its rates from the base pools
            if not a.pairs_base:
                raise SystemExit("--pairs-every needs --pairs-base (and --pairs-base-pools) for its first table")
            (a.work / "pairs").mkdir(parents=True, exist_ok=True)
            vals = cvf.write_build_values(a.work, a.work / "pairs" / "first_build_values.tsv", a.build_swap_min_neff)
            kept = sorted(q.with_suffix("") for q in (a.work / "pairs").glob("g[0-9][0-9][0-9]_s*.npz"))
            first = pairs_fit(a, a.work / "pairs" / "fit_first", kept, vals)
            with (a.work / "journal.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"p4_readout": {"gen": start - 1, "pairs_first": first}}) + "\n")
            print(f"phase 4: first pair table {json.dumps(first)}", flush=True)
        if a.partners and partners_table(a) is None:
            # a run that turns the partner term on between pair refits: its first table from the kept generations' games,
            # so the term is in the very next generation's stack; the next pair refit refits it on the pair fit's games
            kept = sorted(q.with_suffix("") for q in (a.work / "pairs").glob("g[0-9][0-9][0-9]_s*.npz"))
            if not kept:
                raise SystemExit("--partners: no kept generation to measure the first partner table on")
            first = partners_fit(a, a.work / "partners" / "fit_first", [str(k.with_suffix(".npz")) for k in kept],
                                 [str(a.work / "pairs")])
            with (a.work / "journal.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"p4_readout": {"gen": start - 1, "partners_first": first}}) + "\n")
            print(f"phase 4: first partner table {json.dumps(first)}", flush=True)
        print(f"phase 4: pair table {pairs_table(a)}, refit every {a.pairs_every} generation(s) on "
              f"{a.pairs_base} + kept generations, rates from the newest {a.pairs_rate_gens}", flush=True)
    if a.joint:
        if joint_table(a) is None:
            # the first joint tables, before any generation builds with them: the newest generations on disk and every
            # kept chunk (the pair step's), the land table from the newest generation's chunk stack
            gens = [d for d in sorted(a.work.glob("g[0-9][0-9][0-9]")) if d.is_dir() and any(d.glob("s*/draw_log.tsv"))]
            gens = gens[-a.pairs_rate_gens:]
            kept = sorted(q.with_suffix("") for q in (a.work / "pairs").glob("g[0-9][0-9][0-9]_s*.npz"))
            facts = next(iter(sorted(q for gd in reversed(gens) for q in gd.glob("s[0-9]*/stack/goldfish_facts.tsv"))),
                         None)
            if not gens or not kept or facts is None:
                raise SystemExit("--joint needs generations with draw logs, kept chunks (--pairs-every) and a chunk "
                                 "stack's goldfish_facts.tsv for its first tables; --no-joint runs without the search")
            first = joint_fit(a, a.work / "joint" / "fit_first", gens, kept, facts)
            with (a.work / "journal.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"p4_readout": {"gen": start - 1, "joint_first": first}}) + "\n")
            print(f"phase 4: first joint tables {json.dumps(first)}", flush=True)
        print(f"phase 4: joint search on, tables {joint_table(a)}, refit every generation", flush=True)
    # Back-fill the deviation history from every generation dir still on disk (a (gen, set) already recorded is
    # skipped), so a run started before the history existed, or killed mid-record, loses nothing that survives.
    try:
        from tools.deviation_history import append_gen
        for _gd in sorted(p for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir()):
            _n = append_gen(a.work, _gd, names=run_names(a))
            if _n:
                print(f"deviation history: back-filled {_n} rows from {_gd.name}", flush=True)
    except Exception as e:
        print(f"deviation history back-fill failed ({e!r})", flush=True)
    print(f"sets: {', '.join(set_list)} -- ALL drafted every generation, {a.pods} pods split across them; "
          f"the outcome step trains on all {len(set_list)} corpora in ONE step", flush=True)
    for g in range(start, a.generations):
        t0 = time.time()
        # THE GENERATION'S SET. Mutating `a` rather than threading a parameter through draftplay_cmd,
        # deck_readout, card_play_rates and the eval: every one of them reads a.set/a.block fresh at
        # call time, so one assignment here reaches all of them and there is no second source of truth.
        # Pods and deviation pods split across the sets, remainder to the first few.
        ns = len(set_list)
        per_set = [a.pods // ns + (1 if i < a.pods % ns else 0) for i in range(ns)]
        roll_per_set = [a.rollout_pods // ns + (1 if i < a.rollout_pods % ns else 0) for i in range(ns)]
        a.set = set_list[0]
        a.block = BLOCK_OF.get(a.set, a.block)
        gdir = a.work / f"g{g:03d}"
        print(f"gen {g}: opponent prior: {refresh_opp_prior(a, g)}", flush=True)
        # *** RESUME A FINISHED DRAFT STEP. *** A restart used to wipe the generation and redo its long draft
        # step even when only the pilot step had failed. The draft step's outputs stay valid
        # until a net is updated: draft_done.json marks them complete, nets_touched marks the first update (the
        # outcome step). A generation that got that far is redone from scratch, as before.
        done = gdir / "draft_done.json"
        if done.exists() and not (gdir / "nets_touched").exists():
            rec = {"gen": g, **json.loads(done.read_text())}
            pilot_bin = Path(rec["pilot"])
            print(f"gen {g}: RESUMING its finished draft step ({done})", flush=True)
        else:
            # *** CARRY THE RESUME LOGS THROUGH THE WIPE. *** Java records every finished game to
            # <shard>/deviations.tsv.resume.tsv (ResumeLog), which is what lets a killed draft step replay only the
            # games it was holding instead of all of them. This wipe is the one that would destroy them -- it takes the
            # whole generation dir, and it runs BEFORE draftplay(), so preserving them inside draftplay() (which it
            # also does, against its own shard wipe) is too late to help. Everything else in the dir IS stale.
            # *** THE GLOB MUST REACH THE PER-SET LAYOUT. *** Shards are gdir/s*/ in single-set
            # mode but gdir/<SET>/s*/ with --sets, one level deeper, so "s*/..." matched NOTHING
            # in six-set mode and every resume log was destroyed by the wipe below -- the exact
            # thing it was written to survive: a hang in one set cost the finished sets as well,
            # because the whole generation dir went.
            # A FINISHED chunk is parked whole and restored after the wipe (park_finished_chunks); the unfinished ones
            # carry their resume logs and, beside any of them, their draw logs (resume_blobs): the games a resume log
            # holds are not replayed, so their per-card draws exist only in those rows.
            parked = park_finished_chunks(gdir, a.work)
            resume_logs = resume_blobs(gdir)
            # A set that FINISHED survives outright (see the per-set marker below). The marker is written only on
            # success and a skip also requires its corpus dir. Everything else of the generation is SET ASIDE under
            # <work>/_stopped/, never deleted: purging it is the user's decision.
            keep_sets = [c for c in (gdir.iterdir() if gdir.exists() else [])
                         if c.is_dir() and (c / "set_done.json").exists() and (c / "d").exists()]
            aside = "g%03d_%s" % (g, time.strftime("%Y%m%d_%H%M%S"))
            moved = []
            for child in (list(gdir.iterdir()) if gdir.exists() else []):
                if child in keep_sets:
                    continue
                set_aside(child, a.work, aside + "_" + child.name)
                moved.append(child.name)
            if moved:
                print("gen %d: set aside the unfinished %s under %s" % (g, ", ".join(sorted(moved)),
                                                                         a.work / "_stopped"), flush=True)
            gdir.mkdir(parents=True, exist_ok=True)
            if keep_sets:
                print("gen %d: kept %d finished set(s) through the wipe: %s"
                      % (g, len(keep_sets), ", ".join(sorted(c.name for c in keep_sets))), flush=True)
            for rel, blob in resume_logs.items():
                (gdir / rel).parent.mkdir(parents=True, exist_ok=True)
                (gdir / rel).write_bytes(blob)
            restore_parked(gdir, parked)
            if parked:
                print("gen %d: kept %d finished chunk(s) through the wipe: %s"
                      % (g, len(parked), ", ".join(str(rel) for _, rel in parked)), flush=True)
            if resume_logs:
                print("gen %d: kept %d resume log(s), %d recorded games" % (
                    g, len(resume_logs),
                    sum(b.count(b"\nb\t") + b.startswith(b"b\t") for b in resume_logs.values())), flush=True)
            rec = {"gen": g}
            pilot_bin = pilot_bin_for(a, g)
            rec["pilot"] = str(pilot_bin)
            # *** EVERY SET, EVERY GENERATION, EACH IN ITS OWN SUBDIR. ***
            # The corpora must NOT be merged: cand_card indexes into that SET's universe (M10 has
            # 229 cards, M15 has 249), so the same integer means different cards and a merged corpus
            # would be silently wrong. draftplay() is therefore called once per set, and the outcome
            # step takes the six corpora as six --draft-corpus arguments (it accumulates each one's
            # full-batch gradient weighted by its rows and steps ONCE).
            rec["draftplay"] = {}
            rec["decks"] = {}
            # *** ONE JVM FOR ALL SIX SETS (-Daz.sets), NOT ONE PER SET. ***
            # DraftPlay gives pod i set i % n, drafts and builds EVERY pod before any game, and feeds
            # all six sets' games to its one shared queue -- so the straggler tail is paid once a
            # generation instead of once a set, and all decklists are on disk early rather than
            # spread across the whole step. _merge_multiset fans the result back into gdir/<SET>/ so
            # nothing downstream changes. Resume is per GENERATION here (one run, one marker); the
            # per-set path below is kept for --shards and single-set runs.
            if len(set_list) > 1 and a.multiset:
                a.set, a.block = set_list[0], BLOCK_OF.get(set_list[0], a.block)
                mark = gdir / "multiset_done.json"
                if mark.exists() and all((gdir / st / "d").exists() for st in set_list):
                    info = json.loads(mark.read_text())
                    print(f"gen {g}: RESUMING (all {len(set_list)} sets already drafted)", flush=True)
                else:
                    info = draftplay(a, g, pilot_bin, gdir, pods=a.pods, seed_salt=0,
                                     rollout_pods=a.rollout_pods, sets=set_list)
                    mark.write_text(json.dumps(info))
                for st in set_list:
                    rec["draftplay"][st] = info
                    a.set, a.block = st, BLOCK_OF.get(st, a.block)
                    try:
                        rec["decks"][st] = deck_readout(a, gdir / st)
                    except Exception as e:            # a readout must never stop the loop
                        rec["decks"][st] = {"error": str(e)}
                done.write_text(json.dumps({k: rec[k] for k in ("pilot", "draftplay", "decks")}))
                set_list_iter = []
            else:
                set_list_iter = list(enumerate(set_list))
            for si, st in set_list_iter:
                a.set = st
                a.block = BLOCK_OF.get(st, a.block)
                sub = gdir / st if len(set_list) > 1 else gdir
                # *** PER-SET RESUME. *** draft_done.json is written only after ALL SIX sets, so a
                # crash in set four used to redo sets one through three, and a later set would cost
                # proportionally more.
                # Each set already writes into its own directory, so resumability here is free.
                # CONSERVATIVE BY CONSTRUCTION: the marker is written only after the set fully
                # succeeded, and a skip additionally requires the corpus dir to exist, so a missing
                # or partial marker simply redraws the set -- the worst case is the old behaviour.
                mark = sub / "set_done.json"
                if mark.exists() and (sub / "d").exists():
                    try:
                        rec["draftplay"][st] = json.loads(mark.read_text())
                        print(f"gen {g} [{st}]: RESUMING (already drafted this generation)", flush=True)
                    except Exception:
                        mark.unlink(missing_ok=True)     # unreadable marker => redraft
                if st not in rec["draftplay"]:
                    rec["draftplay"][st] = draftplay(a, g, pilot_bin, sub, pods=per_set[si],
                                                     seed_salt=si, rollout_pods=roll_per_set[si])
                    try:
                        mark.write_text(json.dumps(rec["draftplay"][st]))
                    except Exception:
                        pass                             # a marker must never stop the loop
                try:
                    rec["decks"][st] = deck_readout(a, sub)
                except Exception as e:                  # a readout must never stop the loop
                    rec["decks"][st] = {"error": str(e)}
            done.write_text(json.dumps({k: rec[k] for k in ("pilot", "draftplay", "decks")}))
        # Where each set's corpora landed this generation.
        sdirs = {st: (gdir / st if len(set_list) > 1 else gdir) for st in set_list}
        if a.stop_after == "draft":
            print(f"gen {g}: --stop-after draft: stopping (a relaunch resumes this draft step)", flush=True)
            return
        for st in set_list:
            dk = rec["decks"].get(st, {})
            dp = rec["draftplay"].get(st, {})
            print(f"gen {g} [{st}]: top-2 {dk.get('top2_colour_share')}  lands {dk.get('lands_mean')}  "
                  f"creatures {dk.get('creatures_mean')}  colours {dk.get('colours_mean')}  "
                  f"piles {dk.get('piles')}/{dk.get('decks')} wide {dk.get('wide')}  "
                  f"draftplay {json.dumps(dp)}", flush=True)
        # The BUILDER's verdict on this generation's picks, folded into the running per-card table
        # BEFORE the outcome step trains on them (so the rates include this generation).
        # Once per SET. The running per-card state is keyed by card NAME, so a card appearing in
        # several sets pools its evidence -- which is what we want, since it is the same card.
        rec["card_stats"] = {}
        for st in set_list:
            a.set = st
            # *** A FAILURE HERE MUST STOP THE LOOP. *** This step writes wwd.tsv and the play-rate tables that the
            # builder, the drafter, the spell deviations and the per-card residual all train against. When it
            # crashed with check=False, every one of them kept training on the last table that DID get written,
            # and nothing said so. A stopped loop resumes; generations trained on stale targets do not come back.
            rec["card_stats"][st] = run([PY, "-m", "tools.card_play_rates", "--work", a.work,
                                         "--gen-dir", sdirs[st], "--set", st,
                                         "--universe", universe_path(a), "--matrix", matrix_path(a)],
                                        log=sdirs[st] / "card_stats.log", check=True)
        # *** THE PER-CARD VALUES REFRESH HERE, BEFORE ANY NET TRAINS ON THIS GENERATION. ***
        # The value filter folds this generation's draws into each card's estimate, publishes the wwd
        # table and the residual (catching up at a bounded rate, the residual under a pick-shift budget),
        # and the card representation is rebuilt around it. Everything trained below -- the pilot, the
        # drafter, the builders -- therefore trains on the matrix it will be SERVED next generation. Done
        # after training instead, every refresh changed the nets' inputs after they had fitted the old ones.
        rec["opp_decks_stashed"] = stash_decks(a, g, gdir)
        pr = pairs_step(a, g, gdir)
        if pr is not None:
            rec["pairs"] = pr
            print(f"gen {g}: PAIRS {json.dumps({k: v for k, v in pr.items() if k != 'kept'})}", flush=True)
        if a.value_filter:
            tv = time.time()
            run([PY, "-m", "tools.card_value_filter", "update", "--work", a.work, "--gen", str(g),
                 "--drafter", a.work / "drafter.pt", "--budget-pp", str(a.value_budget_pp),
                 "--matrix", matrix_path(a), "--universe", universe_path(a), "--card-index", index_path(a),
                 "--sets", ",".join(set_list), *(["--refit"] if a.value_refit_at == g else [])],
                log=a.work / "value_filter.log", check=True)
            vf = (a.work / "value_filter.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
            print(f"gen {g}: {vf[-1] if vf else 'value filter wrote no summary'}", flush=True)
            rec["value_filter"] = rebuild_representation(a, set_list, g, a.work / "card_residual.tsv", tv)
        jr = joint_step(a, g, gdir)
        if jr is not None:
            rec["joint"] = jr
            print(f"gen {g}: JOINT {json.dumps(jr)}", flush=True)
        if a.frozen_pilot:
            rec["play"] = {"frozen": str(pilot_bin), "matrix": str(pilot_matrix_for(a))}
        elif a.pilot_every <= 1 or g % a.pilot_every == 0:
            rec["play"] = pilot_step(a, g, gdir,
                                     dumps=[sdirs[st] / "dump" for st in set_list
                                            if (sdirs[st] / "dump").exists()])
        else:
            rec["play"] = {"skipped": f"--pilot-every {a.pilot_every}", "pilot": str(pilot_bin)}
        if a.stop_after == "pilot":
            print(f"gen {g}: --stop-after pilot: stopping (a relaunch resumes the draft step; the pilot run already has "
                  f"this generation)", flush=True)
            return
        # ---- the OUTCOME GRADIENT (m10f2's R-NaD step) on every pod's sampled drafts and builds ----
        # FIRST: its corpus was sampled by exactly these weights (pi/mu = 1 before any update), and the rollout
        # step then moves on from where it leaves them. The builder's anchors are staged where train_draft_rnad
        # looks for them (builder_<role>.anchor.pt); the land count is greedy and frozen, so only spell trains.
        (gdir / "nets_touched").write_text(time.strftime("%H:%M:%S"))    # from here a restart redoes the gen
        # *** EVERY GENERATION'S SEATS ARE KEPT AS A SCORE FILE *** (set, pod, seat, share, pool), before the cleanup
        # deletes the generation: the pool-strength model is fitted on them. A file at its path is always whole.
        scores = a.work / "pool_scores" / f"g{g:03d}.tsv"
        if not scores.exists():
            run([PY, "-m", "tools.pool_strength", "scores", "--gen-dir", gdir, "--work", a.work, "--out", scores],
                log=gdir / "pool_scores.log")
        if a.outcome_grad:
            t1o = time.time()
            # Linear ramp on the card-value weights: 0 at generation `start`, full at
            # start + --value-ramp-gens. `g` is the absolute generation, so a RESUMED run does not
            # restart the ramp -- it picks up wherever the accumulated win-when-drawn actually is,
            # which is the quantity the ramp is tracking.
            def ramp(w: float) -> float:
                return value_ramp(a, g, w)
            for r in ROLES:
                shutil.copyfile(a.work / "anchor" / f"builder_{r}.pt", a.work / f"builder_{r}.anchor.pt")
                (a.work / f"builder_{r}.anchor_prev.pt").unlink(missing_ok=True)
            # *** EVERY TRAINING STEP MIXES EVERY SET, BY CONSTRUCTION. ***
            # Every set is drafted every generation, so the six corpora are all THIS generation's and
            # all on-policy (pi/mu = 1 at epoch 0 for each). train_draft_rnad accumulates each
            # corpus's full-batch gradient weighted by its share of the rows and steps ONCE, so the
            # update is a compromise across formats rather than six sequential per-format pulls.
            mix_d = [sdirs[st] / "d" for st in set_list if (sdirs[st] / "d").exists()]
            mix_b = [sdirs[st] / "b" for st in set_list if (sdirs[st] / "b").exists()]
            rec["train_sets"] = [st for st in set_list if (sdirs[st] / "d").exists()]
            if len(mix_d) < len(set_list):
                print(f"gen {g}: only {len(mix_d)}/{len(set_list)} sets have corpora -- "
                      f"{', '.join(rec['train_sets'])}", flush=True)
            # *** THE LEARNED PLAY ESTIMATE, REFIT ON THIS GENERATION'S PICKS BEFORE THEY TRAIN THE DRAFTER. *** It
            # describes the current policy's follow-through, so it must move with the policy: warm-started from the
            # last fit and refit on the newest generations still on disk, this one included.
            play_est_args = []
            if a.play_est:
                pe_gens = [d for d in (a.work / f"g{x:03d}" for x in range(g, g - a.play_est_gens, -1)) if d.exists()]
                init = ["--init", a.work / "play_est.pt"]
                if a.play_est_all:
                    # *** FROM SCRATCH ON EVERY GENERATION'S PICKS. *** A warm start refit on overlapping
                    # generations fits the same picks again each time and drifts into memorising them. The loop
                    # deletes its generation dirs, so each one's draft and build corpora are copied into a store
                    # first, and the fit reads all of it.
                    store = a.work / "play_est_corpora" / f"g{g:03d}"
                    for st in set_list:
                        for part in ("d", "b"):
                            if (sdirs[st] / part).exists() and not (store / st / part).exists():
                                shutil.copytree(sdirs[st] / part, store / st / part)
                    pe_gens = sorted(p for p in (a.work / "play_est_corpora").glob("g[0-9]*") if p.is_dir())
                    init = []
                run([PY, "-m", "tools.play_estimate", "fit", "--gen-dir", *pe_gens, "--work", a.work,
                     *init, "--out", a.work / "play_est.pt", "--matrix", matrix_path(a), "--universe", universe_path(a),
                     "--steps", str(a.play_est_steps), "--seed", str(a.seed + g)],
                    log=gdir / "play_est.log")
                play_est_args = ["--play-est", a.work / "play_est.pt", "--play-est-alpha", str(a.play_est_alpha)]
            # *** THE POOL BASELINE, FITTED ON PAST GENERATIONS ONLY. *** This generation's seats are predicted, never
            # fitted on: their own results would leak into their baseline. The prediction file marks the fit done.
            pool_args = []
            judge = sorted(a.pool_judge_scores.glob("*.tsv")) if a.pool_judge_scores.is_dir() else []
            past = sorted(f for f in (a.work / "pool_scores").glob("g[0-9]*.tsv") if int(f.stem[1:]) < g)
            if a.pool_baseline and not judge and not past and not (gdir / "pool_pred.tsv").exists():
                # *** NOTHING TO FIT YET IS A GENERATION WITHOUT THE BASELINE, SAID ALOUD. *** A run in its own
                # universe (a cube) has no value-collection scores, and its first generation no past ones: the
                # pool model has no rows, so this generation's builder reward is not baselined; the next one is.
                print(f"gen {g}: pool baseline OFF this generation -- no pool scores to fit yet (no judge scores, "
                      f"no earlier generation)", flush=True)
                rec["pool_fit"] = None
            elif a.pool_baseline:
                pred = gdir / "pool_pred.tsv"
                if not pred.exists():
                    run([PY, "-m", "tools.pool_strength", "fit", "--work", a.work,
                         "--judge-scores", *judge,
                         *(["--scores", *past] if past else []), "--predict-gen", gdir, "--pred-out", pred,
                         "--model-out", a.work / "pool_strength.pt", "--loop-weight", str(a.pool_loop_weight),
                         "--halflife", str(a.pool_halflife), "--seeds", str(a.pool_seeds), "--seed", str(a.seed + g)],
                        log=gdir / "pool_fit.log")
                rec["pool_fit"] = json.loads((gdir / "pool_pred.json").read_text(encoding="utf-8"))
                pool_args = ["--pool-baseline", pred]
            run(outcome_train_cmd(a, g, gdir, mix_d, mix_b, play_est_args, pool_args),
                log=gdir / "train_outcome.log")
            oj = [json.loads(line) for line in (gdir / "outcome.jsonl").read_text().splitlines() if line.strip()]
            o = oj[-1] if oj else {}
            # *** is_ratio_last_epoch IS THE GATE ON --og-epochs, SO THIS FILTER MUST KEEP IT. ***
            # train_draft_rnad computes it every generation; dropped here, the off-policy cost sits in
            # a log nobody folds. It is NOT
            # the epoch-0 parity check: `is_ratio` must be ~[1,1,1] or Java and Python disagree,
            # whereas THIS is training drift and is supposed to move. The drafter's extreme rows
            # drift first as epochs grow, which is why the epoch count is the drafter's constraint,
            # not the builder's, and why the builder got a LEARNING RATE instead (og_build_lr is
            # per-net; og_epochs is shared).
            rec["outcome"] = {"draft": {k: o.get("draft", {}).get(k) for k in
                                        ("rows", "is_ratio", "is_ratio_last_epoch", "policy_loss",
                                         "reward_sd", "entropy", "p_top")},
                              **{f"build_{r}": {k: o.get(f"build_{r}", {}).get(k)
                                                for k in ("rows", "is_ratio", "is_ratio_last_epoch",
                                                          "policy_loss", "wwd_in_loss", "rank_in_loss",
                                                          "rank_pairs", "rank_seats")}
                                 for r in ("spell",) if f"build_{r}" in o},
                              **({"pool_baseline": o["pool_baseline"]} if "pool_baseline" in o else {}),
                              "seconds": round(time.time() - t1o, 1)}
        # ---- draft/build rollouts ----
        t1 = time.time()
        # train_draft_rollout takes ONE corpus and ONE deviations file (its card indices are that
        # set's), so it runs once per set rather than on a merged corpus that would mean nothing.
        # Per-SET log and journal: one shared path would have each set clobber the last, and
        # `tj[-1]` would then silently describe only whichever set ran last.
        rec["draft_train_per_set"] = {}
        for st in set_list:
            if not (sdirs[st] / "deviations.tsv").exists():
                continue
            run(rollout_train_cmd(a, g, sdirs[st], sdirs[st] / "train.jsonl"), log=sdirs[st] / "train_draft.log")
            tjs = [json.loads(ln) for ln in (sdirs[st] / "train.jsonl").read_text().splitlines() if ln.strip()]
            rec["draft_train_per_set"][st] = tjs[-1]["draft_rollout"] if tjs else None
        rec["draft_train"] = next((v for v in reversed(list(rec["draft_train_per_set"].values())) if v), None)
        rec["draft_train_s"] = round(time.time() - t1, 1)
        # Every deviation this generation replayed, by card name, into the work dir's append-only history: the
        # generation dir (and its deviations.tsv) is deleted after --keep-gens, and a per-card question such as
        # "does swapping this card in win?" needs many generations of rows.
        try:
            from tools.deviation_history import append_gen
            rec["deviation_history_rows"] = append_gen(a.work, gdir, names=run_names(a))
        except Exception as e:                  # a record must never stop the loop, but it must be seen
            print(f"gen {g}: deviation history NOT recorded ({e!r})", flush=True)
        if a.rollout_board:
            # SIDEBOARDING: the spell net's sideboard head from this generation's sideboard deviations (after the
            # build update, which owns every other weight of builder_spell.pt; before the export that ships it).
            if a.board_train:
                run([PY, "-m", "tools.train_sideboard_from_devs", "--work", a.work, "--gdir", gdir,
                     "--matrix", matrix_path(a), "--universe", universe_path(a), "--index", index_path(a),
                     "--journal", gdir / "train_sideboard.jsonl"], log=gdir / "train_sideboard.log", check=False)
            # The generation dir is deleted after --keep-gens; the board files (games, deviations, postboard draws)
            # and the pod dumps they refer to are what postboard wwd and later head fits are built from.
            try:
                keep = a.work / "board" / ("g%03d" % g)
                for f in gdir.rglob("*"):
                    if f.is_file() and (".board_" in f.name or f.name.endswith(".post")
                                        or (f.parent.name == "dump" and f.name.endswith(".deck.txt"))):
                        dst = keep / f.relative_to(gdir)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst)
            except Exception as e:
                print(f"gen {g}: board files NOT kept ({e!r})", flush=True)
        export(a.work, a)
        snapshot_nets(a.work, g, a)
        # The card representation's per-card term, recomputed from the wwd this generation just
        # folded in. See refresh_residual: after export(), with no corpus pending.
        if not a.value_filter and a.residual_every > 0 and (g + 1) % a.residual_every == 0:
            rec["residual"] = refresh_residual(a, set_list, g)
        # *** IS THE NET STILL ADAPTING TO THE NORMALISED RESIDUAL? ***
        # Rescaling a representation column changes its effective contribution at once while the
        # net's own weight moves slowly, so the next generation runs the OLD net on a NEW input
        # scale. Journalled every generation because the distinction that matters -- still adapting
        # (eval should recover) vs settled-and-still-down (the scale is wrong) -- is only visible
        # as a TREND, and cannot be reconstructed by hand afterwards.
        try:
            from tools.residual_weight import column_sds, measure
            _sds = column_sds(universe_path(a), matrix_path(a), set_list)
            rec["residual_weight"] = {r: measure(a.work / "nets" / f"g{g:03d}" / f"{r}.pt", _sds)
                                      for r in ("drafter", "builder_spell")}
            _d = (rec["residual_weight"] or {}).get("drafter") or {}
            if _d:
                print(f"gen {g}: residual col{_d.get('col', '?')} eff {_d['eff']:.4f} "
                      f"({_d['ratio']:.2f}x median, rank {_d['rank']}/{_d['of']})", flush=True)
        except Exception as e:                      # a diagnostic must never kill a generation
            print(f"gen {g}: residual_weight probe failed: {e}", flush=True)
        # *** THE BEHAVIOURAL HALF, CAPTURED BEFORE --keep-gens WIPES THE CORPUS. ***
        # If the nets are RELEARNING power level after a representation change, the splash rate
        # should keep moving and then settle; if it has settled while the eval is still down, the
        # new equilibrium is the worse one. The corpus is wiped after --keep-gens, so this cannot be
        # reconstructed afterwards.
        try:
            from tools.splash_rate import stats_for_gen
            rec["splash"] = stats_for_gen(gdir, universe_path(a), matrix_path(a))
            _s = rec["splash"]
            if _s.get("splash_rate") is not None:
                print(f"gen {g}: splash rate {_s['splash_rate']*100:.1f}%  "
                      f"colours {_s.get('colours_mean', float('nan')):.2f}  "
                      f"(splash wwd {_s.get('splash_wwd', float('nan')):+.4f} vs main "
                      f"{_s.get('main_wwd', float('nan')):+.4f})", flush=True)
        except Exception as e:
            print(f"gen {g}: splash probe failed: {e}", flush=True)
        # *** THE GENERATION IS DONE HERE -- JOURNAL IT BEFORE THE READOUTS. ***
        # This write used to be the last statement of the loop body, AFTER the eval and decomp
        # blocks. Those take a long time, and `start = journal_gens(j)` counts journalled
        # generations, so a restart during a readout discarded a generation that had already done
        # every piece of real work -- draft step, pilot, outcome training, rollout training and the
        # export -- and redid it. The nets were never rolled back -- only the
        # bookkeeping was -- which is exactly why the two must not share a commit point.
        # Everything after this line is a READOUT: it measures the generation, it is not part of it.
        rec["seconds"] = round(time.time() - t0, 1)
        with j.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"p4": rec}) + "\n")
        print(f"gen {g}: done in {rec['seconds']:.0f} s", flush=True)
        check_shared(a, f"gen {g}")
        if a.anchor_every > 0 and (g + 1) % a.anchor_every == 0:
            snapshot(a.work, a.work / "anchor")
            rec["anchor_refreshed"] = True
        if a.eval_every > 0 and (g + 1) % a.eval_every == 0:
            t2 = time.time()
            # PER SET. The gate is 1v7 > 0.5 and 7v1 lone-Forge < 0.5, and a pooled number across six
            # formats would hide a set that is failing -- which is the whole reason for the breakout.
            rec["eval"] = {}
            for st in set_list:
                a.set = st
                a.block = BLOCK_OF.get(st, a.block)
                # the run's name is in the log's: generation numbers restart in every run, so a bare gNNN overwrote
                # another run's eval log of the same generation
                elog = ROOT / "logs" / (f"p4_eval_{a.work.name}_g{g:03d}_{st}.log" if len(set_list) > 1
                                        else f"p4_eval_{a.work.name}_g{g:03d}.log")
                run(eval_cmd(a, g, st, a.work / "eval_dump" / f"g{g:03d}"), log=elog, check=False)
                rec["eval"][st] = [ln for ln in elog.read_text(errors="replace").splitlines() if "@T" in ln]
                for ln in rec["eval"][st]:
                    print(f"gen {g} [{st}] {ln.strip()}", flush=True)
            rec["eval_seconds"] = round(time.time() - t2, 1)
            # *** EVERY EVALUATED GENERATION IS KEPT WHOLE. *** The next generation rewrites the card matrix, the
            # value filter, the nets and the solver's export in place, so the stack that produced this eval exists
            # only until then. The bundle holds every artifact it read, and `archive_generation restore` puts the
            # loop back on it exactly. Taken right after the eval, before anything in the loop moves.
            try:
                from tools.archive_generation import archive
                rec["archive"] = str(archive(
                    a.work, g, a.pilot_run, pilot_bin_for(a, g + 1), solver_value_for(a), a.mull_head,
                    {"pods": a.eval_pods, "temps": "0", "rrthreads": a.rrthreads, "xmx": a.xmx,
                     "jvm_flags": f"-Daz.xexpand={a.x_expand}"
                                  + f" -Daz.buildfixedlands={a.fixed_lands}"
                                  # how the eval built its decks (its table, from the same values, in its dump dir)
                                  + "".join(" " + f for f in build_decode_flags(
                                      a, a.work / "eval_dump" / f"g{g:03d}"))},
                    set_list, eval_tag=f"{a.work.name}_g{g:03d}",
                    repr_files=[matrix_path(a), universe_path(a), index_path(a)]))
            except Exception as e:                  # an archive must never stop the loop, but it must be seen
                print(f"gen {g}: ARCHIVE FAILED ({e!r}) -- this generation cannot be rolled back to", flush=True)
        # ---- the DECOMPOSITION (the user): is it (A) playing better, or (B) drafting/building better? ----
        # ---- REFRESH THE MULLIGAN HEAD on the loop's own openers (the user: "use the mulligan head and refresh it") ----
        if a.mull_head and a.mull_refresh_every > 0 and (g + 1) % a.mull_refresh_every == 0:
            t4 = time.time()
            # The head is "<stem>.mull.txt" and its checkpoint "<stem>.pt": with_suffix would ask for
            # "<stem>.mull.pt", which is what failed the gen-19 refresh (FileNotFoundError, head kept).
            init = Path(str(a.mull_head).replace(".mull.txt", ".pt"))
            out = ROOT / "data" / "az" / f"mulligan_{a.pilot_run}_g{g:03d}.pt"
            rc = run([PY, "tools/refresh_mulligan_head.py", "--openers", ROOT / "data" / "az" / "openers" / a.pilot_run,
                      "--init", init, "--out", out], log=gdir / "mull_refresh.log", check=False)
            if rc == 0 and out.with_suffix(".mull.txt").exists():
                a.mull_head = out.with_suffix(".mull.txt")
                last = [ln for ln in (gdir / "mull_refresh.log").read_text(errors="replace").splitlines()
                        if ln.startswith("{")]
                rec["mull_refresh"] = {**(json.loads(last[-1]) if last else {}), "seconds": round(time.time() - t4, 1)}
            else:
                rec["mull_refresh"] = {"failed": rc, "kept": str(a.mull_head)}
            print(f"gen {g}: mulligan head refresh -> {rec['mull_refresh']}", flush=True)
        if a.decomp_every > 0 and (g + 1) % a.decomp_every == 0:
            t3 = time.time()
            rec["decomp"] = {}
            logA = ROOT / "logs" / f"p4_play_g{g:03d}.log"
            decks_a = a.play_eval_decks
            if decks_a == "current":
                have = sorted((ROOT / "data" / "az" / "limited").glob(
                    decklist_name(a, 0)[:-3] + "[0-9][0-9][0-9]/decklist.txt"))
                cur = ROOT / "data" / "az" / "limited" / decklist_name(a, g) / "decklist.txt"
                decks_a = str(cur if cur.exists() else have[-1])
                rec["decomp"]["play_decks"] = decks_a
            run([PY, "tools/eval_vs_forge.py", "--weights", pilot_bin_for(a, g + 1), "--name", f"p4_play_g{g:03d}",
                 "--gen", "1", "--pairs", "1080", "--threads", str(a.rrthreads), "--xmx", a.xmx,
                 "--decks", decks_a, "--solver-value", solver_value_for(a), "--mull-head", a.mull_head or "none"],
                log=logA, check=False)
            last = [ln for ln in logA.read_text(errors="replace").splitlines() if '"paired_score"' in ln]
            rec["decomp"]["play"] = json.loads(last[-1]) if last else None
            # *** THE SHAPE OVER GAME LENGTH, NOT JUST THE SCORE (tools/winrate_by_length.py -- read its docstring).
            # *** With the solver's value head refit every generation, "grinds better" and "merely passive" give the
            # same mean: they separate on whether the win rate RISES with length, and on whether the EARLY buckets
            # lift as the pilot learns to play with the solver. Cheap (it reads the eval's own games.tsv), so it is
            # journalled every eval rather than re-derived by hand afterwards.
            try:
                from tools.winrate_by_length import BUCKETS as WL_BUCKETS, games as wl_games
                gl = []
                for leg in ("_a", "_b"):
                    gl += wl_games(ROOT / "logs" / f"p4_play_g{g:03d}_eval1{leg}")
                by = {}
                for lo, hi in WL_BUCKETS:
                    b = [w for t, w in gl if lo <= t <= hi]
                    if len(b) >= 15:
                        by[f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"] = [len(b), round(sum(b) / len(b), 4)]
                rec["decomp"]["winrate_by_length"] = by or None
            except Exception as e:                       # a readout must never fail a generation
                rec["decomp"]["winrate_by_length"] = f"failed: {e}"
            logB = ROOT / "logs" / f"p4_draftonly_g{g:03d}.log"
            run([PY, "tools/draft_eval_vs_forge.py", "--set", a.set, "--block", a.block, "--pods", str(a.eval_pods),
                 "--work", a.work, "--temps", "0", "--rrthreads", str(a.rrthreads), "--xmx", a.xmx, "--forge-piloted",
                 "--matrix", pilot_matrix_for(a), "--card-index", pilot_index_for(a),
                 f"--jvm-flags=-Daz.xexpand={a.x_expand}"
                 + f" -Daz.buildfixedlands={a.fixed_lands}"
                 + "".join(" " + f for f in build_decode_flags(a, gdir / "draftonly"))],
                log=logB, check=False)
            rec["decomp"]["draft_only"] = [ln for ln in logB.read_text(errors="replace").splitlines() if "@T" in ln]
            rec["decomp"]["seconds"] = round(time.time() - t3, 1)
            print(f"gen {g}: DECOMP play {(rec['decomp']['play'] or {}).get('paired_score')}  "
                  f"draft-only {rec['decomp']['draft_only']}", flush=True)
            wl = rec["decomp"].get("winrate_by_length")
            if isinstance(wl, dict):
                print("gen %d: win rate by game length %s" % (g, "  ".join(
                    "%s %.1f%% (n %d)" % (k, 100 * v[1], v[0]) for k, v in wl.items())), flush=True)
        # The readouts, under a key journal_gens does NOT count ("gen" must sit inside "p4" for a
        # record to advance the loop). So an eval that is killed, fails or is skipped can never cost
        # a generation, and a generation is never counted twice.
        if any(k in rec for k in ("eval", "decomp")):
            with j.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"p4_readout": {"gen": g,
                                                   "eval": rec.get("eval"),
                                                   "decomp": rec.get("decomp"),
                                                   "seconds": round(time.time() - t0, 1)}}) + "\n")
        for old in sorted(a.work.glob("g[0-9][0-9][0-9]"))[:-a.keep_gens]:
            shutil.rmtree(old, ignore_errors=True)


if __name__ == "__main__":
    main()
