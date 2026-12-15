"""Check line lengths, break penalties, glued symbols and tie order against all possible partitions.
No models or GPU. From app/: .venv/bin/python -I tests/line_breaks_test.py
"""
from itertools import combinations
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from letter import break_lines  # noqa: E402


def reference(widths, tokens, space, hyphen):
    """Try every contiguous partition. On a tie the earlier predecessor wins, back to the first line."""
    n, m = len(widths), len(tokens)
    best = None
    for cuts in combinations(range(1, m), n - 1):
        if any(tokens[j][2] == "" for j in cuts):
            continue
        lines = list(zip((0, *cuts), (*cuts, m)))
        cost = 0.0
        for (i, j), width in zip(lines, widths):
            length = sum(t[1] for t in tokens[i:j]) + space * sum(t[2] is True for t in tokens[i + 1:j])
            penalty = 0.0
            if j < m and tokens[j][2] is False:
                length += hyphen
                penalty = 0.9
            elif j < m and tokens[j][2] is None:
                prev = tokens[j - 1][0]
                penalty = 0.1 if prev.endswith("—") else 0.3 if prev.endswith("-") else 0.9
            if length > width:
                break
            ragged = (1 - length / width) ** 2 + penalty
            if j == m and n > 1 and length < 0.3 * width:
                ragged += 0.6
            cost += ragged
        else:
            key = (cost, cuts[::-1])
            if best is None or key < best[0]:
                best = key, lines
    return (best[1], best[0][0]) if best else None


def main():
    rng = random.Random(206)
    fits = 0
    for _ in range(1000):
        widths = [rng.randint(1, 32) for _ in range(rng.randint(1, 5))]
        tokens = [(rng.choice(("A", "B-", "C—", "…", "♪")), rng.randrange(640) / 64,
                   rng.choice((True, False, "", None, "c")), "n") for _ in range(rng.randint(1, 9))]
        args = widths, tokens, rng.randrange(320) / 64, rng.randrange(320) / 64
        actual = break_lines(*args)
        assert actual == reference(*args), args
        fits += actual is not None
    assert 0 < fits < 1000
    # A discretionary hyphen is wider than the next syllable. The longer prefix still fits.
    tokens = [("ABC", 9, True, "n"), ("D", 1, False, "n"), ("E", 1, True, "n")]
    assert break_lines([10, 1], tokens, 2, 3) == ([(0, 2), (2, 3)], 0.0)
    print(f"line breaking: 1000 exact comparisons ({fits} fit), disappearing hyphen passed")


if __name__ == "__main__":
    main()
