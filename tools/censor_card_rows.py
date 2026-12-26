"""What is the judge's card row for a card whose activated abilities a Pithing Needle or a Phyrexian Revoker stops?

The judge (the solver value net) reads a card's abilities from its row in its frozen card matrix -- Forge's card script
parsed into labels, the structured cost/type/body block, the per-card residual -- never from the live card. So "this
card's abilities can't be activated" can only reach it as a different row: the same card with those abilities taken
out of its script. This writes those rows, for every card of the given sets that has such abilities, in two variants:

    nonmana   every activated ability but mana abilities (Pithing Needle: ValidSA$ Activated.!ManaAbility)
    all       every activated ability (Phyrexian Revoker); with no mana ability left, the structured block's
              produced colours are cleared too

Each row is built exactly as the judge's own rows were: the script re-parsed by `build_card_script_targets.parse_script`
with the stopped `A:` lines (and keyword abilities that are activated abilities: Equip and its kin) removed, along with
the SVars only they reach; vectored by `ScriptFeatureTable` over the matrix's OWN column list and divided by the matrix's
own scale; the structured block and the residual copied from the card's stored row (the residual is the card's: its
body is still on the battlefield). *** NOTHING IS WRITTEN UNLESS EVERY CARD'S UNCENSORED ROW REBUILDS EXACTLY ***: the
parse, the vocabulary and the scale are checked on the cards themselves first, so a drifted parser cannot slip a row
of another representation in beside the judge's.

The output (AZX1, little-endian) names the judge matrix it extends; Java (`CensorRows`) refuses any other:

    magic "AZX1" | matrix_sig (len-prefixed UTF-8) | count, dim (int32) |
    count x [ name (len-prefixed, lowercased) | variant (len-prefixed) | dim x float32 ]

    .venv\\Scripts\\python.exe -m tools.censor_card_rows --matrix <judge card_matrix.bin> --index <its card_index.txt> \\
        --labels data/az/card_embeddings_script_full.bin.labels.json --out <dir>/judge_censor.bin
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_embed.parse import oracle_text_only  # noqa: E402
from mtg_embed.script_features import SET_FIELDS, ScriptFeatureTable  # noqa: E402
from tools.build_card_script_targets import parse_script  # noqa: E402
from tools.export_draft_universe import read_card_index  # noqa: E402
from tools.forge_paths import forge_home  # noqa: E402

MAGIC = b"AZX1"
VARIANTS = ("nonmana", "all")
MANA_VERBS = ("Mana", "ManaReflected")
# Keyword abilities that ARE activated abilities of a permanent on the battlefield (a Needle stops them). Abilities
# activated from another zone (cycling, unearth) are not censored: the card is censored as it sits in play.
ACTIVATED_KEYWORDS = ("Equip", "Fortify", "Level up", "Outlast", "Crew", "Reconfigure")
# The structured block's produced-colour slots (card_features.feature_vector: produces[WUBRGC], produces_any).
PRODUCES = slice(8, 15)

_SVAR = re.compile(r"^SVar:([^:]+):", re.M)
_DESC = re.compile(r"(?:SpellDescription|Description)\$\s*([^|\n]*)")


def read_azm1(path: Path) -> tuple[str, np.ndarray]:
    """The matrix's sig and its rows (memory-mapped), as tools/export_card_matrix writes them."""
    with path.open("rb") as f:
        blob = f.read(4096)
    assert blob[:4] == b"AZM1", f"not an AZM1 matrix: {path}"
    off = 4
    strs = []
    for _ in range(2):
        n = struct.unpack_from("<i", blob, off)[0]
        strs.append(blob[off + 4:off + 4 + n].decode())
        off += 4 + n
    rows, dim = struct.unpack_from("<ii", blob, off)
    off += 8
    return strs[0], np.memmap(path, dtype="<f4", mode="r", offset=off, shape=(rows, dim))


def table_for(columns: list[str]) -> ScriptFeatureTable:
    """ScriptFeatureTable laid out by the matrix's own column names rather than re-derived from today's corpus: the
    vocabulary the judge was built with, whatever card_scripts.jsonl holds now."""
    t = object.__new__(ScriptFeatureTable)
    t.scripts, t.min_cards, t.prune_to = {}, 0, None
    t.set_vocab = {f: [c.split(":", 1)[1] for c in columns if c.split(":", 1)[0] == f] for f in SET_FIELDS}
    t.num_vocab = [c.split(":", 1)[1] for c in columns if c.startswith("num_present:")]
    t._set_index, base = {}, 0
    for f in SET_FIELDS:
        t._set_index[f] = {k: base + i for i, k in enumerate(t.set_vocab[f])}
        base += len(t.set_vocab[f])
    n = len(t.num_vocab)
    t._n_set, t._num_index = base, {k: i for i, k in enumerate(t.num_vocab)}
    t.i_num_present, t.i_num_value, t.i_words = base, base + n, base + 2 * n
    t.i_no_script = t.i_words + 1
    t.dim = t.i_no_script + 1
    if t.column_labels() != columns:
        raise SystemExit("the column list does not rebuild as a ScriptFeatureTable layout")
    return t


def censor(raw: str, keep_mana: bool) -> tuple[str, list[str]]:
    """The script with its stopped activated abilities removed, and the removed lines. An SVar goes with them only when
    nothing kept reaches it (a SubAbility chain, a cost's SVar): AI hints and the rest no ability names stay."""
    lines = raw.splitlines()
    removed, kept = [], []
    for ln in lines:
        m = re.match(r"A:AB\$\s*(\w+)", ln)
        if m:                                       # an activated ability; A:SP$ is the card's own spell
            if keep_mana and m.group(1) in MANA_VERBS:
                kept.append(ln)
            else:
                removed.append(ln)
        elif ln.startswith("K:") and ln[2:].split(":")[0].strip() in ACTIVATED_KEYWORDS:
            removed.append(ln)
        else:
            kept.append(ln)
    if not removed:
        return raw, []
    defs = {m.group(1): ln for ln in lines for m in [_SVAR.match(ln)] if m}

    def reach(roots: list[str]) -> set[str]:
        seen, todo = set(), list(roots)
        while todo:
            text = todo.pop()
            for name, body in defs.items():
                if name not in seen and re.search(r"\b" + re.escape(name) + r"\b", text):
                    seen.add(name)
                    todo.append(body.split(":", 2)[2] if body.count(":") >= 2 else body)
        return seen

    drop = reach(removed) - reach([ln for ln in kept if not ln.startswith("SVar:")])
    out = [ln for ln in kept if not (ln.startswith("SVar:") and _SVAR.match(ln).group(1) in drop)]
    return "\n".join(out) + "\n", removed + [defs[n] for n in sorted(drop)]


def words_removed(removed: list[str]) -> int:
    """Words of oracle text the removed abilities took: their descriptions (an Equip keyword is its own two words)."""
    n = 0
    for ln in removed:
        if ln.startswith("A:"):
            m = _DESC.search(ln)
            n += len(m.group(1).split()) if m else 0
        elif ln.startswith("K:"):
            n += len(ln[2:].replace(":", " ").split())
    return n


def set_cards(sets: list[str]) -> set[str]:
    """Every card name the given Forge editions list."""
    out: set[str] = set()
    for f in (forge_home() / "res" / "editions").glob("*.txt"):
        t = f.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^Code=(\S+)", t, re.M)
        if not m or m.group(1) not in sets or "[cards]" not in t:
            continue
        for line in t.split("[cards]", 1)[1].split("\n[", 1)[0].splitlines():
            mm = re.match(r"\s*\S+\s+\S+\s+(.+?)(\s+@.*)?$", line)
            if mm:
                out.add(mm.group(1).strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", type=Path, required=True, help="the judge's AZM1 card matrix")
    ap.add_argument("--index", type=Path, required=True, help="its card_index.txt")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/az/card_embeddings_script_full.bin.labels.json",
                    help="the script block's column names (the .labels.json of the script matrix the judge's was built "
                         "from)")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--sets", default="M10,M11,M12,M13,M14,M15")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sig, mat = read_azm1(a.matrix)
    idx, isig = read_card_index(a.index)
    if isig != sig:
        raise SystemExit(f"{a.index} pairs with matrix {isig}, not {sig}")
    columns = json.loads(a.labels.read_text(encoding="utf-8"))["columns"]
    t = table_for(columns)
    ns = t.dim
    nstruct = 49
    if mat.shape[1] != ns + nstruct + 1:
        raise SystemExit(f"matrix width {mat.shape[1]} is not script {ns} + structured {nstruct} + residual 1")
    names = set_cards([s.strip() for s in a.sets.split(",") if s.strip()])
    scripts: dict[str, str] = {}
    for p in (forge_home() / "res" / "cardsfolder").rglob("*.txt"):
        raw = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^Name:(.+)$", raw, re.M)
        if m and m.group(1).strip() in names:
            scripts[m.group(1).strip()] = raw
    text = {}
    for e in json.loads(a.catalog.read_text(encoding="utf-8")):
        text.setdefault(str(e["name"]).lower(), oracle_text_only(e.get("segment", "")))
    print(f"{len(names)} cards in {a.sets}, {len(scripts)} scripts; matrix {sig} {mat.shape[0]}x{mat.shape[1]}",
          flush=True)

    def raw_vec(key: str, rec: dict, words_text: str, minus_words: int = 0) -> np.ndarray:
        t.scripts[key] = rec
        v = t.vector(key, words_text)
        if minus_words:
            n = max(0, len(words_text.split()) - minus_words)
            v[t.i_words] = np.log1p(n)
        return v

    # *** EXACTNESS FIRST. *** Every card's uncensored row, rebuilt, must be its stored row times one divisor.
    ratios, rebuilt = [], {}
    for nm, raw in sorted(scripts.items()):
        r = idx.get(nm.lower())
        if r is None:
            continue
        v = raw_vec(nm.lower(), parse_script(raw), text.get(nm.lower(), ""))
        stored = np.asarray(mat[r, :ns])
        if not np.array_equal(v != 0, stored != 0):
            raise SystemExit(f"{nm}: the rebuilt script block does not match the stored row's labels")
        nz = stored != 0
        ratios.append(v[nz] / stored[nz])
        rebuilt[nm] = (r, v)
    allr = np.concatenate(ratios)
    div = float(np.median(allr))
    for nm, (r, v) in rebuilt.items():
        if not np.allclose(v / div, mat[r, :ns], rtol=1e-6, atol=1e-7):
            raise SystemExit(f"{nm}: the rebuilt row is not the stored row at the matrix's scale {div}")
    print(f"exact: {len(rebuilt)} uncensored rows rebuild their stored rows at scale 1/{div:.6f}", flush=True)

    out_rows = []
    for nm, (r, _v) in sorted(rebuilt.items()):
        raw = scripts[nm]
        for variant in VARIANTS:
            body, removed = censor(raw, keep_mana=(variant == "nonmana"))
            if not removed:
                continue
            rec = parse_script(body)
            v = raw_vec(nm.lower() + "#" + variant, rec, text.get(nm.lower(), ""), words_removed(removed)) / div
            row = np.array(mat[r], dtype=np.float32)
            row[:ns] = v
            if variant == "all" and not any(x.endswith(MANA_VERBS) for x in rec.get("verbs") or ()):
                st = row[ns:ns + nstruct]
                st[PRODUCES] = 0.0                     # no mana ability left: it produces nothing
            changed = int((row != mat[r]).sum())
            out_rows.append((nm.lower(), variant, row))
            print(f"  {nm} [{variant}]: {sum(1 for x in removed if not x.startswith('SVar:'))} abilities removed, "
                  f"{changed} columns change", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    with tmp.open("wb") as f:
        sb = sig.encode("utf-8")
        f.write(MAGIC + struct.pack("<i", len(sb)) + sb + struct.pack("<ii", len(out_rows), mat.shape[1]))
        for nm, variant, row in out_rows:
            for s in (nm, variant):
                b = s.encode("utf-8")
                f.write(struct.pack("<i", len(b)) + b)
            f.write(row.astype("<f4").tobytes())
    tmp.replace(a.out)
    print(f"wrote {a.out}: {len(out_rows)} censored rows "
          f"({sum(1 for _, v, _ in out_rows if v == 'nonmana')} nonmana, "
          f"{sum(1 for _, v, _ in out_rows if v == 'all')} all) extending matrix {sig}", flush=True)


if __name__ == "__main__":
    main()
