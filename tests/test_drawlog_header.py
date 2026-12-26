"""The Java draw log writes ONE header, from one constant: a fresh file and a resumed run's rewrite (DrawLog.retain) must
agree with each other and with the row DrawLog.record writes, or a resumed log reads its rows under the wrong columns."""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "forge-bridge/src/forge/azbridge/DrawLog.java"


def test_one_header_matching_the_row():
    s = SRC.read_text(encoding="utf-8")
    heads = re.findall(r'"game\\tseat\\twon\\tdeck[^"]*"', s)
    assert len(heads) == 2, heads             # HEADER and the postboard file's own header
    main = [h for h in heads if "drawn_t" in h]
    assert len(main) == 1
    assert s.count("write(HEADER)") == 1      # retain's rewrite
    assert s.count("open(PATH, HEADER,") == 1  # the fresh file (an AppendLog whose header is HEADER)
    cols = main[0].strip('"').replace("\\n", "").split("\\t")
    # the row DrawLog.record writes: game, seat, won, deck, drawn, then drawCastColumns' three, shuffleColumns' two
    fmt = re.search(r'line\(String\.format\("([^"]+)"', s).group(1)
    assert fmt.count("%") == len(cols) == 10
