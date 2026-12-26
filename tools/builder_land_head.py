"""What does a limited builder need to decide its land count as the constructed builder does, starting from what it does today?

The constructed builder (NetBuilder.buildConstructed) chooses the land count from the land net's CATEGORICAL head, tells
the spell net that count before every spell (DeckBuilderNet.land_proj), then builds the mana. A limited builder trained
under a fixed 17 has none of that. This gives a limited work dir's three builder nets every module the constructed
builder carries, each starting where it changes nothing:

  land   land_count_head: last layer's weights ZERO and its bias an explicit PRIOR over the counts (--probs, every count
         not listed at --tail): the same distribution for every pool until the head learns from the pool. The prior is
         a warm start: what the head starts from, not a rule it is held to (nothing pulls the head back to it).
  spell  land_proj (the count the spells are built for) and field_pool / field_proj (the sideboard query's expected
         field), both with a zero last layer: the main logits and the sideboard scores are what they were.
  mana   unchanged (the constructed mana net has nothing more).

The drafter is copied unchanged. The output dir holds drafter.pt and builder_{land,spell}.pt, ready for
`phase4_loop --init-nets`.

--reset rewrites the land-count head of existing land nets IN PLACE (each kept beside itself as *.pre_reset.pt): last
layer zero, bias the prior. Every copy a run trains against must get it -- the live net and anchor/ -- or the
anchor's KL pulls toward the old head.

    .venv\\Scripts\\python.exe tools\\builder_land_head.py --src data\\az\\p7h --out data\\az\\os94\\init_nets
    .venv\\Scripts\\python.exe tools\\builder_land_head.py --reset data\\az\\os94p\\builder_land.pt ^
        data\\az\\os94p\\anchor\\builder_land.pt
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.net import LAND_HEAD_MAX, LAND_HEAD_MIN   # noqa: E402
from tools import factored_build as FB                         # noqa: E402

DEFAULT_PROBS = "16:0.1,17:0.8,18:0.1"
DEFAULT_TAIL = 1e-5


def land_prior_logits(probs: str, tail: float) -> torch.Tensor:
    """Log-probabilities over LAND_HEAD_MIN..LAND_HEAD_MAX: the listed counts at their weights, every other count at
    `tail`, renormalised."""
    p = {L: tail for L in range(LAND_HEAD_MIN, LAND_HEAD_MAX + 1)}
    for part in probs.split(","):
        L, w = part.split(":")
        if int(L) not in p:
            raise SystemExit(f"--probs names {L}, outside the head's {LAND_HEAD_MIN}..{LAND_HEAD_MAX}")
        p[int(L)] = float(w)
    t = torch.tensor([p[L] for L in sorted(p)], dtype=torch.float64)
    return torch.log(t / t.sum()).float()


def set_prior(net, prior: torch.Tensor) -> None:
    with torch.no_grad():
        last = net.land_count_head[-1]
        last.weight.zero_()
        last.bias.copy_(prior)


def describe(prior: torch.Tensor) -> str:
    p = prior.exp()
    shown = [(LAND_HEAD_MIN + i, float(p[i])) for i in range(len(p)) if float(p[i]) >= 1e-3]
    rest = 1.0 - sum(x for _, x in shown)
    return ", ".join(f"{L}: {x:.3f}" for L, x in shown) + f"; all other counts together {rest:.2e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="work dir with drafter.pt and builder_{land,spell}.pt")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reset", type=Path, nargs="+", help="land nets whose land-count head is reset in place")
    ap.add_argument("--probs", default=DEFAULT_PROBS, help="the prior: COUNT:WEIGHT,... (renormalised with the tail)")
    ap.add_argument("--tail", type=float, default=DEFAULT_TAIL, help="the weight of every count not in --probs")
    a = ap.parse_args()
    prior = land_prior_logits(a.probs, a.tail)
    dev = torch.device("cpu")

    if a.reset:
        for path in a.reset:
            static_dim = int(torch.load(path, map_location="cpu", weights_only=False)["static_dim"])
            land = FB.Role("land", path, static_dim, dev)
            if not land.net.land_head:
                raise SystemExit(f"{path} has no land-count head to reset")
            backup = path.with_name(path.stem + ".pre_reset.pt")
            if not backup.exists():
                shutil.copyfile(path, backup)
            set_prior(land.net, prior)
            land.save(path, static_dim)
            print(f"reset {path} (backup {backup.name}): {describe(prior)}", flush=True)
        return

    if a.src is None or a.out is None:
        raise SystemExit("--src and --out, or --reset")
    if a.out.resolve() == a.src.resolve():
        raise SystemExit("--out must not be --src: the source nets are another run's")
    a.out.mkdir(parents=True, exist_ok=True)
    static_dim = int(torch.load(a.src / "builder_spell.pt", map_location="cpu", weights_only=False)["static_dim"])

    land = FB.Role("land", a.src / "builder_land.pt", static_dim, dev)
    if land.net.land_head:
        raise SystemExit(f"{a.src}/builder_land.pt already has a land-count head")
    land.net.enable_land_head()
    set_prior(land.net, prior)
    land.save(a.out / "builder_land.pt", static_dim)
    print(f"land: categorical head {LAND_HEAD_MIN}..{LAND_HEAD_MAX}, prior {describe(prior)}", flush=True)

    spell = FB.Role("spell", a.src / "builder_spell.pt", static_dim, dev)
    added = []
    if not spell.net.land_input:
        spell.net.enable_land_input()
        added.append("land_proj")
    if not spell.net.field:
        spell.net.enable_field()
        added.append("field_pool/field_proj")
    for name in ("land_proj", "field_proj"):
        if float(getattr(spell.net, name)[-1].weight.abs().max()) != 0.0:
            raise SystemExit(f"spell net's {name} last layer is not zero")
    spell.save(a.out / "builder_spell.pt", static_dim)
    print(f"spell: added {', '.join(added) or 'nothing'} (zero last layers)", flush=True)

    shutil.copyfile(a.src / "drafter.pt", a.out / "drafter.pt")
    print(f"drafter copied unchanged -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
