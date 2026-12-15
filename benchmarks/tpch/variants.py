"""Write variants/qNN-K.sql: each query with other substitution parameters.

Values are hand-picked inside the TPC-H 3.0 substitution ranges (clause 2.4)
so that a variant keeps the template and the referenced columns and changes
only literals. Q11 keeps its FRACTION. Run from the repository root:

    python3 benchmarks/tpch/variants.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# query -> list of variants, each a list of (old, new) replacements.
# Every `old` must occur in the base text; all occurrences are replaced.
VARIANTS = {
    1: [[("'90' day", "'60' day")], [("'90' day", "'120' day")]],
    2: [[("p_size = 15", "p_size = 38"), ("'%BRASS'", "'%TIN'"), ("'EUROPE'", "'ASIA'")],
        [("p_size = 15", "p_size = 4"), ("'%BRASS'", "'%COPPER'"), ("'EUROPE'", "'AMERICA'")]],
    3: [[("'BUILDING'", "'MACHINERY'"), ("'1995-03-15'", "'1995-03-04'")],
        [("'BUILDING'", "'HOUSEHOLD'"), ("'1995-03-15'", "'1995-03-27'")]],
    4: [[("'1993-07-01'", "'1995-04-01'")], [("'1993-07-01'", "'1997-01-01'")]],
    5: [[("'ASIA'", "'EUROPE'"), ("'1994-01-01'", "'1996-01-01'")],
        [("'ASIA'", "'AMERICA'"), ("'1994-01-01'", "'1993-01-01'")]],
    6: [[("'1994-01-01'", "'1996-01-01'"), ("0.06", "0.03"), ("l_quantity < 24", "l_quantity < 25")],
        [("'1994-01-01'", "'1993-01-01'"), ("0.06", "0.08")]],
    7: [[("'FRANCE'", "'JAPAN'"), ("'GERMANY'", "'CHINA'")],
        [("'FRANCE'", "'UNITED STATES'"), ("'GERMANY'", "'BRAZIL'")]],
    8: [[("'BRAZIL'", "'CANADA'"), ("'ECONOMY ANODIZED STEEL'", "'LARGE BRUSHED BRASS'")],
        [("'BRAZIL'", "'INDIA'"), ("'AMERICA'", "'ASIA'"),
         ("'ECONOMY ANODIZED STEEL'", "'STANDARD POLISHED TIN'")]],
    9: [[("'%green%'", "'%blue%'")], [("'%green%'", "'%ivory%'")]],
    10: [[("'1993-10-01'", "'1994-07-01'")], [("'1993-10-01'", "'1994-12-01'")]],
    11: [[("'GERMANY'", "'JAPAN'")], [("'GERMANY'", "'PERU'")]],
    12: [[("('MAIL', 'SHIP')", "('AIR', 'TRUCK')"), ("'1994-01-01'", "'1996-01-01'")],
         [("('MAIL', 'SHIP')", "('FOB', 'RAIL')"), ("'1994-01-01'", "'1993-01-01'")]],
    13: [[("'%special%requests%'", "'%pending%deposits%'")],
         [("'%special%requests%'", "'%express%packages%'")]],
    14: [[("'1995-09-01'", "'1993-03-01'")], [("'1995-09-01'", "'1997-06-01'")]],
    15: [[("'1996-01-01'", "'1993-04-01'")], [("'1996-01-01'", "'1997-07-01'")]],
    16: [[("'Brand#45'", "'Brand#12'"), ("'MEDIUM POLISHED%'", "'LARGE PLATED%'"),
          ("(49, 14, 23, 45, 19, 3, 36, 9)", "(1, 7, 13, 21, 27, 33, 41, 47)")],
         [("'Brand#45'", "'Brand#34'"), ("'MEDIUM POLISHED%'", "'SMALL ANODIZED%'"),
          ("(49, 14, 23, 45, 19, 3, 36, 9)", "(2, 8, 15, 22, 29, 37, 44, 50)")]],
    17: [[("'Brand#23'", "'Brand#41'"), ("'MED BOX'", "'SM CASE'")],
         [("'Brand#23'", "'Brand#15'"), ("'MED BOX'", "'LG PACK'")]],
    18: [[("> 300", "> 312")], [("> 300", "> 315")]],
    19: [[("'Brand#12'", "'Brand#21'"), ("'Brand#23'", "'Brand#45'"), ("'Brand#34'", "'Brand#52'"),
          ("l_quantity >= 1 and l_quantity <= 1 + 10", "l_quantity >= 5 and l_quantity <= 5 + 10"),
          ("l_quantity >= 10 and l_quantity <= 10 + 10", "l_quantity >= 15 and l_quantity <= 15 + 10"),
          ("l_quantity >= 20 and l_quantity <= 20 + 10", "l_quantity >= 25 and l_quantity <= 25 + 10")],
         [("'Brand#12'", "'Brand#33'"), ("'Brand#23'", "'Brand#14'"), ("'Brand#34'", "'Brand#41'"),
          ("l_quantity >= 1 and l_quantity <= 1 + 10", "l_quantity >= 8 and l_quantity <= 8 + 10"),
          ("l_quantity >= 10 and l_quantity <= 10 + 10", "l_quantity >= 18 and l_quantity <= 18 + 10"),
          ("l_quantity >= 20 and l_quantity <= 20 + 10", "l_quantity >= 28 and l_quantity <= 28 + 10")]],
    20: [[("'forest%'", "'azure%'"), ("'1994-01-01'", "'1996-01-01'"), ("'CANADA'", "'JAPAN'")],
         [("'forest%'", "'lime%'"), ("'1994-01-01'", "'1993-01-01'"), ("'CANADA'", "'KENYA'")]],
    21: [[("'SAUDI ARABIA'", "'KENYA'")], [("'SAUDI ARABIA'", "'ARGENTINA'")]],
    22: [[("('13', '31', '23', '29', '30', '18', '17')", "('11', '14', '15', '19', '20', '21', '25')")],
         [("('13', '31', '23', '29', '30', '18', '17')", "('10', '12', '16', '22', '26', '28', '34')")]],
}


def main():
    out = ROOT / "variants"
    out.mkdir(exist_ok=True)
    for q, variants in VARIANTS.items():
        base = (ROOT / f"q{q:02}.sql").read_text()
        for k, edits in enumerate(variants, 1):
            text = base
            for old, new in edits:
                if old not in base:
                    raise SystemExit(f"Q{q} variant {k}: {old!r} not in base query")
                text = text.replace(old, new)
            assert text != base
            (out / f"q{q:02}-{k}.sql").write_text(text)


if __name__ == "__main__":
    main()
