"""The builder's partner table (tools/partner_lift.shrink and write_build_table): what the builder and the drafter read.

Each guards a silent failure: a table left in pp makes one partner outweigh a whole deck of card values (the builder adds
it to build_values.tsv's win shares); a negative slope pushes the partners a card's own effect asks for out of its deck;
a class whose two halves disagree keeps a value its own data does not support.
"""
import csv

from tools.partner_lift import COLS, shrink


def _row(card, size, first, first_se, more, more_se, h=(None, None, None, None)):
    r = {c: "" for c in COLS}
    r.update(card=card, source="s", param="p", filter="f", class_size=str(size), decks="500", mean_partners="2",
             share_none="0.1", first_mean="0.9", more_mean="1.5", drawn_pp="+0.0", drawn_se="0.5",
             first_pp=f"{first:+.4f}", first_se=f"{first_se:.4f}", more_pp=f"{more:+.4f}", more_se=f"{more_se:.4f}",
             members=f"{card.lower()}_partner")
    f0, f1, m0, m1 = (first, first, more, more) if h[0] is None else h
    r.update(first_h0=f"{f0:+.4f}", first_h1=f"{f1:+.4f}", more_h0=f"{m0:+.4f}", more_h1=f"{m1:+.4f}")
    return r


def _fit(tmp_path, rows):
    p = tmp_path / "partner_lift.tsv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "build_partners.tsv"
    shrink(p, 300, out)
    return {r["card"]: r for r in csv.DictReader(open(out, encoding="utf-8"), delimiter="\t")}


def test_table_is_in_the_value_tables_unit_and_never_negative(tmp_path):
    # a spread of strong, well-measured classes, so the group's spread beyond noise is large and little is shrunk
    rows = [_row(f"Good{i}", 10, 4.0 + i, 0.2, 0.5, 0.1) for i in range(6)]
    rows.append(_row("Bad", 10, -5.0, 0.2, -1.0, 0.1))
    t = _fit(tmp_path, rows)
    assert 0.03 < float(t["Good0"]["first"]) < 0.05        # about 4 pp per drawn copy -> about 0.04 win share
    assert "Bad" not in t or (float(t["Bad"]["first"]) == 0.0 and float(t["Bad"]["more"]) == 0.0)


def test_a_class_whose_halves_disagree_is_shrunk_to_nothing(tmp_path):
    rows = [_row(f"Good{i}", 10, 4.0 + i, 0.2, 0.5, 0.1) for i in range(6)]
    rows.append(_row("Split", 10, 5.0, 0.2, 0.5, 0.1, h=(12.0, -2.0, 0.5, 0.5)))
    t = _fit(tmp_path, rows)
    assert float(t["Split"]["first"]) == 0.0
    assert float(t["Split"]["more"]) > 0.0
