"""Refresh the mulligan head on the loop's OWN games: merge a run's logged openers, fine-tune, refit V(k), export.

The user (2026-09-15): "just use the mulligan head and refresh it". In Phase 4 the head OWNS the mulligan
(MulliganHead.OWNED): 0-1 / 6-7-land sevens mulligan by rule, 2-5 lands and every later mulligan are the head's,
both ways. Its calibration then has to be OUR pilot's -- what a kept hand, and a mulligan, are worth when this
pilot plays them -- not Forge's. rnad_loop --log-openers already writes every generation's opening hands and results
(data/az/openers/<run>/<tag>.Forge.npz, the mulligan-v2 corpus format). This tool:

  1. merges every <tag>.Forge.npz of --openers into ONE set, P4 (card indices remapped through a union pool);
  2. fine-tunes the head from --init on P4, held out on --holdout (our own openers from games never trained on);
  3. refits the format-level V shift on P4 -- our pilot's own post-mulligan win rate (gate_mulligan_forge
     --fit-shift) -- and gates the head on --holdout: calibration, price, and the rule on fresh sevens;
  4. exports the .mull.txt (Java parity fixtures from --holdout) and loads it in Java: MulliganHead refuses a file
     that fails parity, and a loop JVM that refused it would crash.

    .venv\\Scripts\\python.exe tools\\refresh_mulligan_head.py --openers data\\az\\openers\\p4pilot \\
        --init data\\az\\mulligan_v2_m10.pt --out data\\az\\mulligan_p4_g019.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
FORGE = Path(r"C:\Users\Nadav\Documents\Forge-2.0.14")
sys.path.insert(0, str(ROOT))
from tools.jvm import JAVA_BIN as JDK   # noqa: E402  the project runtime: its JVM options are baked in
EMBED = ROOT / "data" / "az" / "card_embeddings_script365.bin"


def merge_openers(files: list[Path], out_dir: Path, tag: str = "P4") -> tuple[int, int]:
    """Concatenate mulligan-v2 opener files into one `<tag>.Forge.npz`, remapping card ids through a union pool."""
    pools = [json.loads(f.with_name(f.name.replace(".npz", ".pool.json")).read_text(encoding="utf-8"))["cards"]
             for f in files]
    union = sorted({n for p in pools for n in p})
    uid = {n: i for i, n in enumerate(union)}
    parts = {k: [] for k in ("hand", "deck_cards", "deck_ref", "deck_size", "on_play", "num_mulligans",
                             "n_to_bottom", "won", "skill_bucket", "valid", "forge_keep", "game", "seat", "batch")}
    deck_off = 0
    for fi, (f, pool) in enumerate(zip(files, pools)):
        z = np.load(f)
        remap = np.array([uid[n] for n in pool] + [-1], dtype=np.int32)      # index -1 stays -1
        parts["hand"].append(np.where(z["hand"] >= 0, remap[z["hand"]], -1).astype(np.int32))
        parts["deck_cards"].append(np.where(z["deck_cards"] >= 0, remap[z["deck_cards"]], -1).astype(np.int32))
        parts["deck_ref"].append((z["deck_ref"] + deck_off).astype(np.int32))
        deck_off += len(z["deck_cards"])
        parts["game"].append(z["game"].astype(np.int64) + fi * 10_000_000)       # unique across files
        for k in ("deck_size", "on_play", "num_mulligans", "n_to_bottom", "won", "skill_bucket", "valid",
                  "forge_keep", "seat", "batch"):
            parts[k].append(z[k])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tag}.Forge.npz", **{k: np.concatenate(v) for k, v in parts.items()})
    (out_dir / f"{tag}.Forge.pool.json").write_text(json.dumps({"cards": union}), encoding="utf-8")
    return int(sum(len(np.load(f)["hand"]) for f in files)), len(union)


def run(cmd, log: Path):
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(str(c) for c in cmd[:3])} ... see {log}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openers", type=Path, required=True, help="data/az/openers/<run>: the loop's logged openers")
    ap.add_argument("--holdout", type=Path, required=True,
                    help="a directory of <TAG>.Forge.npz openers from games never trained on (whole corpora held out)")
    ap.add_argument("--init", type=Path, required=True, help="the head to fine-tune from (.pt)")
    ap.add_argument("--out", type=Path, required=True, help="the refreshed head (.pt); the .mull.txt beside it")
    ap.add_argument("--gate-device", default="cpu", choices=["cpu", "cuda"],
                    help="where the gate scores (cuda only on an idle box)")
    ap.add_argument("--fresh-decks", type=int, default=400, help="gate: held-out decks dealt fresh sevens")
    a = ap.parse_args()
    files = sorted(a.openers.glob("*.Forge.npz"))
    if not files:
        raise SystemExit(f"no openers in {a.openers}")
    stage = a.out.with_suffix("")
    stage = stage.parent / (stage.name + "_data")
    shutil.rmtree(stage, ignore_errors=True)
    n, npool = merge_openers(files, stage)
    hold = sorted(a.holdout.glob("*.Forge.npz"))
    if not hold:
        raise SystemExit(f"no openers in {a.holdout}")
    print(f"merged {len(files)} opener files -> P4: {n} openers, {npool} cards; held out {[h.name for h in hold]}",
          flush=True)
    logs = a.out.with_suffix("")
    run([PY, "tools/train_mulligan_v2.py", "--data", stage, "--events", "Forge", "--embed", EMBED, "--init", a.init,
         "--holdout-data", a.holdout, "--out", a.out], logs.with_name(logs.name + "_train.log"))
    gj = a.out.with_suffix(".gate.json")
    htag = hold[0].name.split(".")[0]
    run([PY, "tools/gate_mulligan_forge.py", "--ckpt", a.out, "--data", a.holdout, "--tag", htag, "--fit-shift", stage,
         "--shift-tag", "P4", "--fresh-decks", a.fresh_decks, "--device", a.gate_device, "--json", gj],
        logs.with_name(logs.name + "_gate.log"))
    mull = a.out.with_suffix(".mull.txt")
    run([PY, "tools/export_mulligan_v2.py", "--ckpt", a.out,
         "--pool", stage / "P4.Forge.pool.json", *[h.with_name(h.name.replace(".npz", ".pool.json")) for h in hold],
         # --all-cards: the per-card part depends on the card's embedding alone, so the head reads every catalog card,
         # not only the ones its openers held; a card outside the export makes the seat's mulligan fall back to the
         # policy, and a new set is all such cards
         "--fixtures", hold[0], "--vshift", gj.with_suffix(".vshift.json"), "--all-cards", "--out", mull],
        logs.with_name(logs.name + "_export.log"))
    jar = next(FORGE.glob("forge-gui-desktop-*-jar-with-dependencies.jar"))
    p = subprocess.run([str(JDK / "java"), "-cp",
                        f"{ROOT / 'forge-bridge' / 'out'};{jar};{FORGE / 'lib'}/*", "forge.azbridge.MulliganHead",
                        str(mull)], cwd=str(ROOT), capture_output=True, text=True)
    head = [ln for ln in (p.stdout + p.stderr).splitlines() if "MULLIGAN HEAD" in ln or "PARITY" in ln]
    if p.returncode != 0 or not head:
        raise SystemExit(f"Java refused {mull}:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    g = json.loads(gj.read_text())
    print(json.dumps({"mull": str(mull), "openers": n, "java": head[0][:160],
                      **{k: g.get(k) for k in ("calibration_kept7", "calibration_kept6", "price_7to6", "price_6to5")},
                      "fresh": json.loads(gj.with_suffix(".fresh.json").read_text()),
                      "vshift": json.loads(gj.with_suffix(".vshift.json").read_text())}), flush=True)


if __name__ == "__main__":
    main()
