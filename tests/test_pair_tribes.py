"""The pair table's tribal column reads which creature types a card cares about from Forge's scripts. A misread is
silent: it hands one pooled weight to every pair of the wrong cards, and the fit still passes its checks."""
import pytest

from tools.pair_values import BASICS, lands_of, rarity_of, tribes


def _fdn():
    try:
        rar = rarity_of("Foundations")
    except Exception as e:  # no Forge install on this machine
        pytest.skip(f"no Forge editions: {e}")
    names = sorted(n for n in rar if n not in BASICS)
    return [n for n, land in zip(names, lands_of(names)) if not land]


def test_cares_read_from_scripts():
    names = _fdn()
    T, Rf, types = tribes(names)
    cares = {n: {types[k] for k in range(len(types)) if Rf[i, k]} for i, n in enumerate(names)}
    # deck hints and "among cards you control" filters
    assert "Elf" in cares["elvish archdruid"]
    assert "Elf" in cares["dwynen's elite"]
    assert "Goblin" in cares["krenko, mob boss"]
    assert "Angel" in cares["giada, font of hope"]
    assert "Vampire" in cares["stromkirk bloodthief"]
    # a non-X filter, an opponent's creature, the card's own types, and tokens it makes are not caring
    for n in ("wildwood scourge", "juggernaut", "infernal vessel", "kellan, planar trailblazer", "skyknight squire",
              "valkyrie's call", "cat collector", "goblin negotiation", "guarded heir"):
        assert not cares[n], (n, cares[n])
